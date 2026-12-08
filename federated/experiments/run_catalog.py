"""Run one dashboard experiment and register its status and artifacts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import getpass
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from threading import Event, Thread
import uuid

from federated.experiments.catalog import EXPERIMENTS, ROOT, REFERENCE, read_record
from federated.data_prep.prepare_data import dirichlet_alpha, dirichlet_partition_name
from federated.monitoring.http_status import print_http_progress
from federated.monitoring.live_status import StatusReporter, write_json_atomic


LOCAL_CONFIG = ROOT / "servidor/operacion/config-local.json"
HTTP_CONFIG = ROOT / "federated/configs/config-architecture-smoke.json"


class ExperimentRun:
    def __init__(self, args):
        self.args = args
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.folder = args.results.resolve() / "experiment-catalog" / f"{args.experiment}-{stamp}-{uuid.uuid4().hex[:5]}"
        self.folder.mkdir(parents=True)
        self.status = StatusReporter(self.folder / "status.json", status="running", phase="starting",
                                     artifact=str(self.folder.relative_to(args.results.resolve())))

    def command(self, stage, *command, env=None):
        self.status.update(phase=stage)
        print(stage, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    def module(self, stage, module, *options, env=None):
        self.command(stage, sys.executable, "-u", "-m", module, *map(str, options), env=env)

    def prepare(self, models, partition=None):
        config = read_record(LOCAL_CONFIG)
        alpha = self.args.dirichlet_alpha or config["dirichlet_alpha"]
        partition = partition or dirichlet_partition_name(alpha)
        rounds, local_epochs = self.args.rounds, self.args.local_epochs
        parameters = f"{partition} · {rounds} rounds · {local_epochs} epochs per round"
        if self.args.experiment == "centralized":
            rounds, local_epochs = self.args.epochs or 6, 1
            parameters = f"{rounds} pooled training epochs"
        self.status.update(parameters=parameters)
        config.update(output_dir=str(self.folder), rounds=rounds, local_epochs=local_epochs,
                      partition=partition, dirichlet_alpha=alpha, models=models)
        path = self.folder / "config.json"
        write_json_atomic(path, config)
        self.module(f"Preparing shared image manifests ({partition})", "federated.data_prep.prepare_data",
                    "--config", path, "--dirichlet-alpha", alpha)
        return path

    def sequential(self, models, partition=None):
        path = self.prepare(models, partition)
        stage = "Training the pooled CNN" if self.args.experiment == "centralized" else "Training the selected models"
        self.module(stage, "federated.learning.run_experiment", "--config", path)
        return path


def run_with_manual_farms(run: ExperimentRun) -> None:
    """Compare models with workers started in three separate terminals."""
    training = run.args.experiment == "training"
    pooled_reference = training and not run.args.federated_only
    config_path = run.prepare(["centralized"] if pooled_reference else [])
    config = read_record(config_path)
    results_root = run.args.results.resolve()
    live = results_root / "live"
    if pooled_reference:
        run.module("Training the pooled reference on the shared split", "federated.learning.run_experiment",
                   "--config", config_path)
    trials = (("fedavg", "sample_weighted"), ("fedprox", "sample_weighted")) if training else (
        ("fedavg", "sample_weighted"), ("fedavg", "equal_client"))
    alpha = config["dirichlet_alpha"]
    for farm in ("farm-1", "farm-2", "farm-3"):
        print(f'& $py -m clientes --farm {farm} --config "{config_path}" --dirichlet-alpha {alpha} '
              f'--status-dir "{live}" --checkpoint-dir "{run.folder}" --keep-waiting', flush=True)
    completed = {}
    for algorithm, rule in trials:
        output = run.folder / f"{algorithm}-{rule}"
        run.module(f"RabbitMQ coordinator: {algorithm} / {rule}", "servidor", "--config", config_path,
                   "--partition", config["partition"], "--algorithm", algorithm, "--aggregation-rule", rule,
                   "--quorum", 3, "--status-dir", live, "--output-dir", output)
        state = read_record(live / "coordinator.json")
        result = read_record(output / state.get("result_file", ""))
        if len(result.get("rounds", [])) != run.args.rounds or any(row["status"] != "complete" for row in result["rounds"]):
            raise RuntimeError(f"{algorithm} / {rule} did not commit all requested rounds")
        key = "fedavg_equal" if rule == "equal_client" else algorithm
        completed[key] = result
        write_json_atomic(run.folder / "manual-models.json", {"models": completed})
    print("Comparison saved. Stop the three reusable farm processes with Ctrl+C.", flush=True)


def run_rabbitmq(run: ExperimentRun) -> None:
    rounds = 2 if run.args.pi_host else run.args.rounds
    run.status.update(parameters=f"{rounds} rounds per successful trial · {run.args.local_epochs} local epochs")
    if run.args.pi_host:
        cases = [flag for case in run.args.pi_case for flag in ("--case", case)]
        run.command("Running the Raspberry Pi LAN trial suite", sys.executable,
                    str(ROOT / "servidor/operacion/run_pi_lan_experiment.py"), "--host", run.args.pi_host,
                    "--output", str(run.folder / "lan"), "--remote-run-name", run.folder.name,
                    "--local-epochs", str(run.args.local_epochs), *cases)
        return
    # A separate vhost keeps the exercise from taking jobs from interactive farm terminals.
    vhost = run.folder.name
    broker = ["docker", "exec", "federated-demo-rabbitmq", "rabbitmqctl"]
    run.command("Creating isolated RabbitMQ vhost", *broker, "add_vhost", vhost)
    trials = []
    try:
        run.command("Configuring local farm connections", *broker, "set_permissions", "-p", vhost, "guest", ".*", ".*", ".*")
        env = {**os.environ, "RABBITMQ_HOST": "127.0.0.1", "RABBITMQ_PORT": "5673", "RABBITMQ_VHOST": vhost,
               "RABBITMQ_USER": "guest", "RABBITMQ_PASSWORD": "guest"}
        for case, farms, expected in (("full", ("farm-1", "farm-2", "farm-3"), "complete"),
                                      ("partial", ("farm-1", "farm-2"), "partial_quorum")):
            output = run.folder / case
            live = output / "live"
            quorum = len(farms)
            options = ["--dropout", "farm-3"] if quorum == 2 else []
            with ExitStack() as cleanup:
                workers = []
                for farm in farms:
                    output.mkdir(exist_ok=True)
                    stream = cleanup.enter_context((output / f"{farm}.log").open("wb"))
                    worker = subprocess.Popen([sys.executable, "-m", "clientes", "--farm", farm,
                                               "--status-dir", str(live), "--checkpoint-dir", str(output)],
                                              cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    workers.append(worker)
                    cleanup.callback(stop_process, worker)
                run.module(f"RabbitMQ {case} quorum · {quorum} farms", "servidor", "--quorum", quorum,
                           "--rounds", run.args.rounds, "--local-epochs", run.args.local_epochs,
                           "--status-dir", live, "--output-dir", output, "--worker-wait-timeout", 60, *options, env=env)
                for worker in workers:
                    if worker.wait(timeout=20):
                        raise RuntimeError(f"farm process failed; check {output}")
            result = read_record(output / read_record(live / "coordinator.json")["result_file"])
            if not result.get("rounds") or any(row["status"] != expected for row in result["rounds"]):
                raise RuntimeError(f"unexpected round outcome in {case}")
            trials.append({"case": case, "quorum": quorum, "expected": expected, "result": result})
            write_json_atomic(run.folder / "summary.json", {"trials": trials})
    finally:
        subprocess.run([*broker, "delete_vhost", vhost], cwd=ROOT, check=False)


def stop_process(proc):
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=8)


def benchmark_pi(run: ExperimentRun) -> None:
    import paramiko

    host = run.args.pi_host
    run.status.update(phase=f"Connecting to dario@{host}")
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        try:
            ssh.connect(host, username="dario", timeout=8)
        except paramiko.AuthenticationException:
            password = getpass.getpass(f"SSH password for dario@{host}: ")
            ssh.connect(host, username="dario", password=password, look_for_keys=False, allow_agent=False, timeout=8)
        target = f"/home/dario/farmfl-final/verification/{run.folder.name}.json"
        command = ("cd /home/dario/farmfl-final && "
                   "if [ -f federated/edge/benchmark_farm_device.py ]; then "
                   ".venv/bin/python -m federated.edge.benchmark_farm_device "
                   "--output " + shlex.quote(target) + "; else "
                   ".venv/bin/python -m federated.benchmark_farm_device --output " + shlex.quote(target) + "; fi")
        run.status.update(phase="Measuring LeafLab inference on Raspberry Pi")
        _, stdout, stderr = ssh.exec_command(command, timeout=90)
        print(stdout.read().decode("utf-8", "replace"), end="")
        if stdout.channel.recv_exit_status():
            raise RuntimeError(stderr.read().decode("utf-8", "replace"))
        with ssh.open_sftp() as sftp:
            sftp.get(target, str(run.folder / "device-benchmark.json"))


def run_http_comparison(run: ExperimentRun) -> None:
    key = run.args.experiment
    mode = run.args.mode or "both"
    config = read_record(HTTP_CONFIG)
    config.update(output_dir=str(run.folder / "prepared"), rounds=run.args.rounds,
                  local_epochs=run.args.local_epochs,
                  http_live_status=True)
    path = run.folder / "config.json"
    write_json_atomic(path, config)
    run.status.update(parameters=f"{run.args.rounds} rounds · {run.args.local_epochs} epochs per round",
                      transport="http", experiment=key, mode=mode, total_rounds=run.args.rounds,
                      local_epochs=run.args.local_epochs, partition=config["partition"],
                      algorithm="fedavg", architecture=config["architecture"],
                      num_clients=config["num_clients"])
    options = ("--config", path, "--output-dir", run.folder)
    if key == "dropout":
        stage = "Injecting worker dropout in both HTTP architectures"
        module = "federated.experiments.run_dropout_comparison"
        options += ("--drop-farm", "farm-3", "--drop-on-round", 2)
    elif mode == "both":
        stage = "Comparing fixed and rotating HTTP"
        module = "federated.experiments.run_architecture_comparison"
    else:
        stage = f"Running {mode} HTTP"
        module = ("federated.experiments.run_http_smoke" if mode == "fixed"
                  else "federated.experiments.run_rotating_smoke")
        options = ("--config", path, "--output-dir", run.folder / mode,
                   "--partition", config["partition"], "--timeout", "900")
    print(f"Dashboard results directory: {run.args.results.resolve()}", flush=True)
    done = Event()
    first_stage = "rotating" if mode == "rotating" else "fixed"
    progress = Thread(target=print_http_progress, args=(run.folder, config, done, first_stage), daemon=True)
    progress.start()
    try:
        run.module(stage, module, *options)
    finally:
        done.set()
        progress.join()


def execute(run: ExperimentRun) -> None:
    key = run.args.experiment
    if key == "training" and run.args.full:
        run.module("Training FedAvg and FedProx at 150 images per label", "federated.experiments.run_replicates",
                   "--base-config", REFERENCE / "expanded-budget-150-alpha05/base-config.json",
                   "--output-root", run.folder, "--partition", "dirichlet_alpha_0.5")
        run.module("Summarizing paired replicates", "federated.analysis.summarize_replicates", "--root", run.folder)
        run.module("Training the pooled baseline", "federated.experiments.run_pooled_replicate_baseline",
                   "--matrix-root", run.folder, "--output-dir", run.folder / "baseline")
    elif run.args.manual_farms:
        run_with_manual_farms(run)
    elif key == "centralized":
        run.sequential(["centralized"], partition="iid")
    elif key == "training":
        run.sequential(["centralized", "fedavg", "fedprox"])
    elif key == "aggregation":
        run.sequential(["fedavg", "fedavg_equal"])
    elif key in ("topology", "dropout"):
        run_http_comparison(run)
    elif key == "rabbitmq":
        run_rabbitmq(run)
    elif key == "simulation":
        config = run.sequential(["hierarchical"], partition="iid")
        run.module("Mixing farm updates over the simulated ring", "federated.experiments.run_gossip_ring",
                   "--config", config, "--output-dir", run.folder / "ring")
    elif key == "plantdoc":
        models = ["--models", *run.args.plantdoc_models] if run.args.plantdoc_models else []
        run.module("Evaluating the existing checkpoints on PlantDoc", "federated.external_validation.evaluate_plantdoc",
                   "--output", run.folder, *models)
    elif run.args.pi_host:
        benchmark_pi(run)
    else:
        run.module("Measuring LeafLab on this computer", "federated.edge.benchmark_farm_device",
                   "--output", run.folder / "device-benchmark.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*EXPERIMENTS, "centralized"))
    parser.add_argument("--results", type=Path, default=Path("servidor/results"),
                        help="use the same results directory as the dashboard")
    parser.add_argument("--rounds", type=int, default=3, help="round budget for local and HTTP runs (Pi suite uses two per successful trial)")
    parser.add_argument("--local-epochs", type=int, default=1, help="local epochs per round for federated runs")
    parser.add_argument("--mode", choices=("fixed", "rotating", "both"),
                        help="run one HTTP topology or compare both (topology default: both)")
    parser.add_argument("--dirichlet-alpha", type=dirichlet_alpha,
                        help="custom farm partition for the short training and aggregation comparisons")
    parser.add_argument("--full", action="store_true", help="run the full three-seed training comparison")
    parser.add_argument("--manual-farms", action="store_true",
                        help="run the comparison over RabbitMQ with three independently started farms")
    parser.add_argument("--federated-only", action="store_true", help="skip pooled training in the manual training comparison")
    parser.add_argument("--epochs", type=int, help="pooled training epochs for the standalone centralized run (default: 6)")
    parser.add_argument("--plantdoc-models", nargs="+", type=Path, help="pooled run directories for PlantDoc")
    parser.add_argument("--pi-host", help="use a trusted Raspberry Pi SSH host for rabbitmq or leaflab")
    parser.add_argument("--pi-case", action="append", default=[], help="run a selected Raspberry Pi RabbitMQ scenario")
    args = parser.parse_args()
    if min(args.rounds, args.local_epochs) < 1:
        parser.error("rounds and local epochs must be positive")
    if args.mode is not None and args.experiment != "topology":
        parser.error("--mode applies only to topology")
    if args.experiment == "dropout" and args.rounds < 2:
        parser.error("dropout requires at least two rounds")
    if args.full and args.experiment != "training":
        parser.error("--full applies to the training comparison")
    if args.manual_farms and (args.full or args.experiment not in ("training", "aggregation")):
        parser.error("--manual-farms applies to the short training and aggregation comparisons")
    if args.federated_only and (args.experiment != "training" or not args.manual_farms):
        parser.error("--federated-only requires training --manual-farms")
    if args.epochs is not None and (args.experiment != "centralized" or args.epochs < 1):
        parser.error("--epochs must be positive and applies to centralized")
    if args.plantdoc_models and args.experiment != "plantdoc":
        parser.error("--plantdoc-models applies to PlantDoc")
    if args.dirichlet_alpha is not None and (args.full or args.experiment not in ("training", "aggregation")):
        parser.error("--dirichlet-alpha applies to short training and aggregation comparisons")
    if args.pi_host and args.experiment not in ("rabbitmq", "leaflab"):
        parser.error("--pi-host applies to rabbitmq and leaflab")
    if args.pi_case and (args.experiment != "rabbitmq" or not args.pi_host):
        parser.error("--pi-case requires rabbitmq --pi-host")
    run = ExperimentRun(args)
    if args.manual_farms:
        run.status.update(mode="manual_farms")
    print(f"Results: {run.folder}", flush=True)
    run.status.start_heartbeat(3)
    try:
        execute(run)
    except KeyboardInterrupt:
        run.status.update(status="stopped", phase="Stopped by operator")
        raise SystemExit(130) from None
    except Exception as exc:
        run.status.update(status="failed", phase=str(exc))
        raise
    else:
        run.status.update(status="complete", phase="Results saved")
    finally:
        run.status.stop_heartbeat()


if __name__ == "__main__":
    main()
