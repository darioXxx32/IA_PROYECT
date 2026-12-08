"""Launch three local HTTP farm processes, run a CNN smoke, and preserve evidence."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

from federated.experiments.dropout_evidence import artifact_reference, build_dropout_artifact
from federated.monitoring.http_status import prepare_http_status


ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_logged(command: list[str], logfile: Path) -> None:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {logfile}")


def wait_ready(process: subprocess.Popen, farm_id: str, url: str,
               timeout_seconds: float, logfile: Path) -> dict:
    deadline = time.monotonic() + timeout_seconds
    last_error = "no response"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{farm_id} worker exited with {process.returncode}; see {logfile}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("farm_id") == farm_id and payload.get("status") == "ready":
                return payload
            last_error = f"unexpected health response {payload}"
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(0.2)
    raise TimeoutError(f"{farm_id} did not become ready: {last_error}; see {logfile}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-http-validation.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--drop-farm", help="test only: stop this worker at the selected Fit round")
    parser.add_argument("--drop-on-round", type=int, help="test only: Fit round for fail-stop injection")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/http-validation"))
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if bool(args.drop_farm) != (args.drop_on_round is not None):
        parser.error("--drop-farm and --drop-on-round must be supplied together")
    if args.drop_on_round is not None and args.drop_on_round <= 0:
        parser.error("--drop-on-round must be positive")
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "process-logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    status_args = prepare_http_status(config, output_dir)
    data_dir = Path(config["output_dir"]) / "data"
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    prepare_log = log_dir / "prepare-data.log"
    run_logged([sys.executable, "-m", "federated.data_prep.prepare_data", "--config", str(config_path)], prepare_log)
    partition_data = json.loads((data_dir / f"partition-{args.partition}.json").read_text(encoding="utf-8"))
    farms = [client["client_id"] for client in partition_data["clients"]]
    configured_rounds = args.rounds if args.rounds is not None else config["rounds"]
    if args.drop_farm and args.drop_farm not in farms:
        parser.error(f"--drop-farm must be one of the prepared farms: {farms}")
    if args.drop_on_round and args.drop_on_round > configured_rounds:
        parser.error("--drop-on-round cannot exceed the configured round count")
    checkpoint_dir = output_dir / "worker-checkpoints"
    workers = []
    handles = []
    worker_args = []
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        for farm_id in farms:
            port = free_port()
            address = f"http://127.0.0.1:{port}"
            log_path = log_dir / f"{farm_id}.log"
            handle = log_path.open("w", encoding="utf-8")
            worker_command = [sys.executable, "-m", "federated.communication.http.http_worker", "--farm", farm_id,
                 "--config", str(config_path), "--partition", args.partition,
                 "--host", "127.0.0.1", "--port", str(port),
                 "--checkpoint-dir", str(checkpoint_dir), *status_args]
            if farm_id == args.drop_farm:
                worker_command.extend(["--simulate-drop-on-round", str(args.drop_on_round)])
            process = subprocess.Popen(
                worker_command,
                cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                creationflags=creation_flags)
            workers.append((farm_id, address, process, log_path))
            handles.append(handle)
            worker_args.extend(["--worker", f"{farm_id}={address}"])
        health = []
        for farm_id, address, process, log_path in workers:
            health.append(wait_ready(process, farm_id, address, 30.0, log_path))
        (log_dir / "health.json").write_text(json.dumps(health, indent=2), encoding="utf-8")
        command = [sys.executable, "-u", "-m", "federated.communication.http.http_coordinator",
                   "--config", str(config_path), "--partition", args.partition,
                   "--algorithm", args.algorithm, "--aggregation-rule", args.aggregation_rule,
                   "--timeout", str(args.timeout), "--output-dir", str(output_dir), *worker_args, *status_args]
        if args.rounds is not None:
            command.extend(["--rounds", str(args.rounds)])
        coordinator_log = log_dir / "coordinator.log"
        print("Starting HTTP coordinator and three farm processes", flush=True)
        try:
            run_logged(command, coordinator_log)
        except RuntimeError as exc:
            if not args.drop_farm:
                raise
            log_lines = coordinator_log.read_text(encoding="utf-8", errors="replace").splitlines()
            failure_detail = "\n".join(log_lines[-12:])
            if "simulated_worker_dropout" not in failure_detail:
                raise
            run_id = None
            completed = []
            for line in log_lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") == "run_started":
                    run_id = event["run_id"]
                if isinstance(event.get("round"), int):
                    completed.append({"round": event["round"], "model_version": event["round"],
                                      "status": "complete", "participants": event.get("participants", farms),
                                      "sample_count": sum(len(client["train_indices"])
                                                          for client in partition_data["clients"]),
                                      "validation": {"accuracy": event.get("validation_accuracy")},
                                      "round_seconds": event.get("round_seconds"),
                                      "http_entity_body_bytes": event.get("payload_bytes")})
            if run_id is None:
                raise RuntimeError(f"could not identify the failed run; see {coordinator_log}") from exc
            error = f"{args.drop_farm} returned HTTP 503 on Fit round {args.drop_on_round}"
            artifact = build_dropout_artifact(
                architecture="fixed", run_id=run_id, partition=args.partition,
                algorithm=args.algorithm, aggregation_rule=args.aggregation_rule,
                farms=farms, completed_rounds=completed,
                failed_round=args.drop_on_round, failed_farm=args.drop_farm,
                last_committed_model_version=len(completed), error=error,
                config=dict(config, rounds=configured_rounds, seed=config.get("seed")),
                logs=[*(artifact_reference(log_dir / f"{farm_id}.log", ROOT) for farm_id in farms),
                      artifact_reference(coordinator_log, ROOT)],
                failure_detail=failure_detail)
            artifact_path = output_dir / f"dropout-fixed-{run_id}.json"
            artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
            print(f"Expected worker dropout recorded: {artifact_path}", flush=True)
            return
        result_paths = sorted(output_dir.glob(f"http-{args.algorithm}-{args.partition}-*.json"),
                              key=lambda item: item.stat().st_mtime)
        if not result_paths:
            raise FileNotFoundError("coordinator completed without a result JSON")
        result_path = result_paths[-1]
        result = json.loads(result_path.read_text(encoding="utf-8"))
        run_config_path = output_dir / f"config-{result['run_id']}.json"
        report = [
            "# Direct HTTP CNN smoke run",
            "",
            f"- Run ID: `{result['run_id']}`.",
            f"- Partition: `{args.partition}`; farms: {', '.join(farms)}.",
            f"- Algorithm: `{args.algorithm}`; aggregation rule: `{args.aggregation_rule}`.",
            f"- Completed rounds: {len(result['rounds'])}/{result['config']['rounds']}.",
            f"- Test samples: {result['global_test']['samples']}; accuracy: {result['global_test']['accuracy']:.4f}; macro-F1: {result['global_test']['macro_f1']:.4f}.",
            f"- HTTP entity-body bytes (FitIns + FitRes): {result['communication_entity_body_bytes']:,}.",
            f"- Total elapsed time: {result['elapsed_seconds']:.2f} s; includes local worker training and request/response wait.",
            "",
            "| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for row in result["rounds"]:
            report.append(f"| {row['round']} | {', '.join(row['participants'])} | {row['sample_count']} | {row['http_entity_body_bytes']:,} | {row['round_seconds']:.2f} | {row['validation']['accuracy']:.4f} |")
        report += [
            "",
            "## Scope and limits",
            "",
            "This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.",
            "",
            "A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.",
            "",
            "## Artifacts",
            "",
            f"- Result JSON: `{artifact_reference(result_path, ROOT)}`.",
            f"- Run config: `{artifact_reference(run_config_path, ROOT)}`.",
            f"- Worker/coordinator logs and health snapshot: `{artifact_reference(log_dir, ROOT)}`.",
            "- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.",
            "",
        ]
        (output_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
        print(f"HTTP smoke result: {result_path}", flush=True)
        print(f"HTTP smoke report: {output_dir / 'REPORT.md'}", flush=True)
    finally:
        for _farm, _address, process, _log in workers:
            if process.poll() is None:
                process.terminate()
        for _farm, _address, process, _log in workers:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
