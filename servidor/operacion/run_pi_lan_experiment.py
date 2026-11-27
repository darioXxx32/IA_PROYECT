"""Run the RabbitMQ LAN check with the coordinator on the Pi and workers on this PC."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OPERATION_DIR = "servidor/operacion"
CONFIG_NAME = "config-rabbitmq.json"
MANIFESTS = (
    "results/rabbitmq/data/train.json",
    "results/rabbitmq/data/test.json",
    "results/rabbitmq/data/partition-dirichlet_alpha_0.5.json",
)
FARMS = ("farm-1", "farm-2", "farm-3")


def verify_inputs(sftp, base):
    """Check identical data across hosts, including an existing Pi installation."""
    for remote_operation in (OPERATION_DIR, "demo"):
        remote_config_path = f"{remote_operation}/{CONFIG_NAME}"
        try:
            with sftp.open(f"{base}/{remote_config_path}") as stream:
                remote_config_bytes = stream.read()
            break
        except FileNotFoundError:
            continue
    else:
        raise FileNotFoundError(f"RabbitMQ configuration missing on the Pi under {base}")

    local_config_bytes = (ROOT / OPERATION_DIR / CONFIG_NAME).read_bytes()
    local_config = json.loads(local_config_bytes)
    remote_config = json.loads(remote_config_bytes)
    if (local_config.pop("output_dir").replace("\\", "/") != f"{OPERATION_DIR}/results/rabbitmq"
            or remote_config.pop("output_dir").replace("\\", "/") != f"{remote_operation}/results/rabbitmq"
            or local_config != remote_config):
        raise ValueError("Windows and Raspberry Pi RabbitMQ configurations differ")

    hashes = {}
    for relative in MANIFESTS:
        with sftp.open(f"{base}/{remote_operation}/{relative}") as stream:
            remote_hash = hashlib.sha256(stream.read()).hexdigest()
        local_hash = hashlib.sha256((ROOT / OPERATION_DIR / relative).read_bytes()).hexdigest()
        if remote_hash != local_hash:
            raise ValueError(f"Windows and Raspberry Pi manifest differs: {relative}")
        hashes[f"{OPERATION_DIR}/{relative}"] = remote_hash

    module = "federated.communication.rabbitmq.rabbitmq_coordinator"
    try:
        sftp.stat(f"{base}/{module.replace('.', '/')}.py")
    except FileNotFoundError:
        module = "federated.rabbitmq_coordinator"
        sftp.stat(f"{base}/{module.replace('.', '/')}.py")
    config_hashes = {
        "windows": hashlib.sha256(local_config_bytes).hexdigest(),
        "raspberry_pi": hashlib.sha256(remote_config_bytes).hexdigest(),
    }
    return module, remote_config_path, hashes, config_hashes


def invoke(ssh, command, allowed=(0,)):
    _, stdout, stderr = ssh.exec_command(command, timeout=25)
    output = stdout.read().decode()
    error = stderr.read().decode()
    code = stdout.channel.recv_exit_status()
    if code not in allowed:
        raise RuntimeError(f"Pi command exited {code}: {error.strip()}")
    return output.strip(), code


def read_json(sftp, path):
    try:
        with sftp.open(path) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def start_workers(recipients, cwd, env, artifacts, stack):
    for farm in recipients:
        log = stack.enter_context((artifacts / f"{farm}.txt").open("wb"))
        command = [sys.executable, "-u", "-m", "clientes", "--farm", farm,
                   "--checkpoint-dir", str(cwd / "checkpoints"),
                   "--status-dir", str(cwd / "status")]
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop_worker, process)
        state_file = cwd / "status" / "workers" / f"{farm}.json"
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{farm} exited; see {log.name}")
            if state_file.exists() and json.loads(state_file.read_bytes()).get("status") == "ready":
                break
            time.sleep(0.3)
        else:
            raise TimeoutError(f"{farm} did not become ready")


def stop_worker(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def trial(ssh, sftp, base, coordinator_module, remote_config, out, stage, env, experiment, remote_run_name, local_epochs):
    from contextlib import ExitStack

    name, recipients, quorum, rounds, absent, wait, timeout, expected = experiment
    local_case = out / name
    local_case.mkdir()
    remote_case = f"{base}/verification/{remote_run_name}/{name}"
    remote_results = f"{base}/federated/results/rabbitmq/{remote_run_name}/{name}"
    live = f"{base}/federated/results/live"
    status_path = f"{live}/coordinator.json"
    init = read_json(sftp, status_path).get("run_id")
    invoke(ssh, f"mkdir -p {shlex.quote(remote_case)} {shlex.quote(remote_results)}")
    command = [
        ".venv/bin/python", "-u", "-m", coordinator_module,
        "--config", remote_config, "--quorum", str(quorum),
        "--rounds", str(rounds), "--dropout", absent, "--timeout", str(timeout),
        "--output-dir", remote_results, "--status-dir", live,
    ]
    if wait is not None:
        command.extend(("--worker-wait-timeout", str(wait)))
    remote_log = f"{remote_case}/coordinator.txt"
    command_text = shlex.join(command)
    (local_case / "invocation.txt").write_text(command_text + "\n", encoding="utf-8")
    remote = (f"cd {shlex.quote(base)} && set -a && . ./.broker.env && set +a && "
              f"exec timeout --signal=INT 140 {command_text} >{shlex.quote(remote_log)} 2>&1")
    begin = time.monotonic()
    events = []
    with ExitStack() as stack:
        if wait is None:
            start_workers(recipients, stage / name, env, local_case, stack)
        _, stdout, _ = ssh.exec_command(remote)
        status = {}
        if wait is not None:
            while time.monotonic() - begin < 25 and not stdout.channel.exit_status_ready():
                status = read_json(sftp, status_path)
                if status.get("run_id") != init and status.get("phase") == "waiting_for_workers":
                    events.append(status)
                    break
                time.sleep(0.4)
            if status.get("phase") != "waiting_for_workers" or status.get("run_id") == init:
                sftp.get(remote_log, str(local_case / "coordinator.txt"))
                raise RuntimeError(f"Coordinator did not enter waiting phase for {name}")
            start_workers(recipients, stage / name, env, local_case, stack)
        last = None
        while not stdout.channel.exit_status_ready():
            status = read_json(sftp, status_path)
            signature = tuple(str(status.get(key)) for key in ("run_id", "round", "event"))
            if status.get("run_id") != init and signature != last:
                events.append(status)
                last = signature
            if time.monotonic() - begin >= 150:
                raise TimeoutError(name)
            time.sleep(0.3)
        code = stdout.channel.recv_exit_status()
        status = read_json(sftp, status_path)
        events.append(status)
        sftp.get(remote_log, str(local_case / "coordinator.txt"))
        if code == 0:
            image = f"{remote_case}/dashboard.png"
            _, screenshot_code = invoke(
                ssh, f"XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-0 "
                     f"grim -o HDMI-A-2 {shlex.quote(image)}", allowed=(0, 1, 127))
            if screenshot_code == 0:
                sftp.get(image, str(local_case / "dashboard.png"))
    (local_case / "states.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    files = sftp.listdir(remote_results)
    summaries = [file for file in files if file.endswith(".json")]
    result = None
    models = {}
    for model in sorted(file for file in files if file.endswith(".pt")):
        digest, _ = invoke(ssh, f"sha256sum {shlex.quote(f'{remote_results}/{model}')}")
        models[model] = digest.split()[0]
    if len(summaries) == 1:
        result = read_json(sftp, f"{remote_results}/{summaries[0]}")
        sftp.get(f"{remote_results}/{summaries[0]}", str(local_case / "result.json"))
    if expected in ("complete", "partial_quorum"):
        assert code == 0 and result is not None and models, (name, code, status.get("event"))
        assert len(result["rounds"]) == rounds, name
        assert all(r["status"] == expected and r["participants"] == list(recipients)
                   for r in result["rounds"]), name
        for farm in recipients:
            log = (local_case / f"{farm}.txt").read_text(encoding="utf-8", errors="replace")
            assert all(f"training round={row['round']} local_epochs={local_epochs}\n" in log
                       for row in result["rounds"]), (name, farm, local_epochs)
        assert result["global_test"]["samples"] == 195, name
    else:
        assert code == 1 and not summaries and not models and "checkpoints" not in files, name
        expected_message = {"startup_timeout": "Startup timeout: 2/3",
                            "round_timeout": "quorum 3 not met; received 2"}[expected]
        assert expected_message in status.get("event", ""), status
        assert status["round"] == (0 if expected == "startup_timeout" else 1)
    print(f"{name}: {expected}, {status['event']}", flush=True)
    return {"case": name, "expected": expected, "workers_started": list(recipients),
            "quorum": quorum, "run_id": status["run_id"], "code": code,
            "round": status["round"], "event": status["event"],
            "worker_wait_timeout_seconds": wait, "round_timeout_seconds": timeout,
            "result": result, "final_models_sha256": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.1.25")
    parser.add_argument("--known-host-alias", default="192.168.1.24",
                        help="existing trusted OpenSSH host key on the Pi's wired IP")
    parser.add_argument("--user", default="dario")
    parser.add_argument("--pi-dir", default="/home/dario/farmfl-final")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--remote-run-name", help="unique directory name for this run on the Pi")
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--case", action="append", choices=("full-1", "partial-1", "full-2", "partial-2",
                                                             "startup-timeout", "round-timeout"),
                        help="limit execution to selected scenarios")
    args = parser.parse_args()
    if args.local_epochs < 1:
        parser.error("--local-epochs must be positive")
    import paramiko

    stamp = datetime.now(timezone.utc).strftime("pi-lan-%Y%m%dT%H%M%SZ")
    out = args.output or ROOT / "federated" / "results" / "raspberry-pi-lan" / stamp
    remote_run_name = args.remote_run_name or out.name
    if not remote_run_name.isascii() or not remote_run_name.replace("-", "").replace("_", "").isalnum():
        parser.error("the remote run name must contain only letters, digits, dashes or underscores")
    scenarios = (
        ("full-1", FARMS, 3, 2, "none", 75, 45, "complete"),
        ("partial-1", FARMS[:2], 2, 2, "farm-3", 75, 45, "partial_quorum"),
        ("full-2", FARMS, 3, 2, "none", 75, 45, "complete"),
        ("partial-2", FARMS[:2], 2, 2, "farm-3", 75, 45, "partial_quorum"),
        ("startup-timeout", FARMS[:2], 3, 1, "none", 20, 45, "startup_timeout"),
        ("round-timeout", FARMS[:2], 3, 1, "none", None, 12 if args.local_epochs == 1 else 30, "round_timeout"),
    )
    with paramiko.SSHClient() as ssh:
        ssh.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        keys = ssh.get_host_keys()
        if not keys.lookup(args.host) and keys.lookup(args.known_host_alias):
            keys.add(args.host, "ssh-ed25519", keys[args.known_host_alias]["ssh-ed25519"])
        ssh.connect(args.host, username=args.user, password=getpass("Pi SSH password: "),
                    look_for_keys=False, allow_agent=False, timeout=8)
        ssh.get_transport().set_keepalive(15)
        out.mkdir(parents=True, exist_ok=False)
        with ssh.open_sftp() as sftp, tempfile.TemporaryDirectory(prefix="farmfl-win-lan-") as stage:
            base = args.pi_dir
            module, config, hashes, config_hashes = verify_inputs(sftp, base)
            experiment_config = read_json(sftp, f"{base}/{config}")
            experiment_config["local_epochs"] = args.local_epochs
            config_bytes = (json.dumps(experiment_config, indent=2) + "\n").encode()
            remote_evidence = f"{base}/verification/{remote_run_name}"
            invoke(ssh, f"mkdir -p {shlex.quote(remote_evidence)}")
            remote_config = f"{remote_evidence}/config-used.json"
            with sftp.open(remote_config, "wb") as stream:
                stream.write(config_bytes)
            (out / "config-used.json").write_bytes(config_bytes)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            with sftp.open(f"{base}/.broker.env") as stream:
                for line in stream.read().decode().splitlines():
                    key, _, value = line.partition("=")
                    if key in {"RABBITMQ_PORT", "RABBITMQ_VHOST", "RABBITMQ_USER", "RABBITMQ_PASSWORD"}:
                        env[key] = value
            env["RABBITMQ_HOST"] = args.host
            with socket.create_connection((args.host, int(env["RABBITMQ_PORT"])), timeout=6) as probe:
                source_ip = probe.getsockname()[0]
            pi_hw, _ = invoke(ssh, "tr '\\0' '\\n' </proc/device-tree/model; uname -srm; ip -br -4 addr show wlan0")
            case_path = f"{base}/federated/results/live/coordinator.json"
            initial = read_json(sftp, case_path)
            _, idle_code = invoke(ssh, "systemctl --user is-active --quiet farmfl-final-coordinator",
                                  allowed=(0, 3, 4))
            if idle_code == 0:
                assert initial.get("phase") == "waiting_for_workers" and not initial.get("ready_farms"), initial
                invoke(ssh, "systemctl --user stop farmfl-final-coordinator")
            results = []
            summary = {"experiment": "Raspberry Pi fixed coordinator via Wi-Fi LAN",
                       "recorded_utc": stamp, "windows": platform.platform(),
                       "windows_ip": source_ip, "pi_ip": args.host, "pi": pi_hw.splitlines(),
                       "broker_port": int(env["RABBITMQ_PORT"]), "manifest_sha256": hashes,
                       "configuration_sha256": config_hashes, "raspberry_pi_config": remote_config,
                       "trial_configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
                       "local_epochs_per_round": args.local_epochs, "trials": results}
            try:
                for scenario in scenarios:
                    if args.case and scenario[0] not in args.case:
                        continue
                    results.append(trial(ssh, sftp, base, module, remote_config, out, Path(stage), env, scenario, remote_run_name,
                                         args.local_epochs))
                    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            finally:
                if idle_code == 0:
                    invoke(ssh, f"systemd-run --user --unit=farmfl-final-coordinator --collect "
                                f"--working-directory={shlex.quote(base)} {shlex.quote(base + '/start-coordinator.sh')}")
            remote_dir = f"{base}/verification/{remote_run_name}"
            sftp.put(str(out / "summary.json"), f"{remote_dir}/summary.json")
    print(f"Evidence: {out}")


if __name__ == "__main__":
    main()
