"""Start three farm processes and run a real-CNN round-robin aggregation smoke."""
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

import torch

from federated.learning.model import build_model
from federated.experiments.dropout_evidence import artifact_reference, build_dropout_artifact
from federated.communication.rotating.rotating_node import post_binary
from federated.communication.rotating.rotating_protocol import select_aggregator
from federated.learning.run_experiment import evaluate, loader, seed_everything
from federated.communication.serialization import decode_state, encode_state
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
            raise RuntimeError(f"{farm_id} exited with {process.returncode}; see {logfile}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if (payload.get("farm_id") == farm_id and payload.get("status") == "ready"
                    and payload.get("role") == "farm_and_round_robin_aggregator"):
                return payload
            last_error = f"unexpected health response {payload}"
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(0.2)
    raise TimeoutError(f"{farm_id} did not become ready: {last_error}; see {logfile}")


def get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_model(url: str, timeout: float) -> tuple[dict, dict[str, torch.Tensor]]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return decode_state(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-architecture-smoke.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--drop-farm", help="test only: stop this worker at the selected Fit round")
    parser.add_argument("--drop-on-round", type=int, help="test only: Fit round for fail-stop injection")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/architecture-comparison/rotating"))
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if bool(args.drop_farm) != (args.drop_on_round is not None):
        parser.error("--drop-farm and --drop-on-round must be supplied together")
    if args.drop_on_round is not None and args.drop_on_round <= 0:
        parser.error("--drop-on-round must be positive")
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("dataset", "output_dir"):
        configured = Path(config[key])
        config[key] = str(configured if configured.is_absolute() else ROOT / configured)
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    status_args = prepare_http_status(config, output_dir)
    log_dir = output_dir / "process-logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config["output_dir"]) / "data"
    prepare_log = log_dir / "prepare-data.log"
    run_logged([sys.executable, "-m", "federated.data_prep.prepare_data", "--config", str(config_path)],
               prepare_log)
    partition_data = json.loads((data_dir / f"partition-{args.partition}.json").read_text(encoding="utf-8"))
    farms = [client["client_id"] for client in partition_data["clients"]]
    if len(farms) < 2:
        parser.error("rotating aggregation requires at least two farms")
    if args.drop_farm and args.drop_farm not in farms:
        parser.error(f"--drop-farm must be one of the prepared farms: {farms}")
    if args.drop_on_round and args.drop_on_round > config["rounds"]:
        parser.error("--drop-on-round cannot exceed the configured round count")

    workers = []
    handles = []
    peer_urls = {}
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        for farm in farms:
            address = f"http://127.0.0.1:{free_port()}"
            peer_urls[farm] = address
        for farm in farms:
            log_path = log_dir / f"{farm}.log"
            handle = log_path.open("w", encoding="utf-8")
            command = [sys.executable, "-m", "federated.communication.rotating.rotating_node",
                       "--farm", farm, "--config", str(config_path),
                       "--partition", args.partition,
                       "--host", "127.0.0.1", "--port", peer_urls[farm].rsplit(":", 1)[1],
                       "--output-dir", str(output_dir),
                       "--timeout", str(args.timeout), *status_args]
            if farm == args.drop_farm:
                command.extend(["--simulate-drop-on-round", str(args.drop_on_round)])
            for peer in farms:
                command.extend(["--peer", f"{peer}={peer_urls[peer]}"])
            process = subprocess.Popen(command, cwd=ROOT, stdout=handle,
                                       stderr=subprocess.STDOUT,
                                       creationflags=creation_flags)
            workers.append((farm, peer_urls[farm], process, log_path))
            handles.append(handle)

        health = [wait_ready(process, farm, url, 30.0, log_path)
                  for farm, url, process, log_path in workers]
        (log_dir / "health.json").write_text(json.dumps(health, indent=2), encoding="utf-8")

        seed_everything(config["seed"], config.get("torch_threads", 2))
        summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
        architecture = config.get("architecture", "leaf_cnn")
        initial_model = build_model(architecture, len(summary["classes"]))
        initial_state = {key: tensor.detach().cpu().clone()
                         for key, tensor in initial_model.state_dict().items()}
        run_id = uuid.uuid4().hex[:12]
        first_leader = select_aggregator(farms, 1)
        command_metadata = {
            "schema_version": 1, "message_type": "aggregate_round",
            "run_id": run_id, "round": 1, "model_version": 0,
            "aggregator_id": first_leader, "sender_id": "launcher", "farms": farms,
            "peer_urls": peer_urls, "partition": args.partition,
            "architecture": architecture, "algorithm": args.algorithm,
            "aggregation_rule": args.aggregation_rule,
            "local_epochs": config["local_epochs"],
            "total_rounds": config["rounds"],
            "learning_rate": config["learning_rate"],
            "mu": config.get("fedprox_mu", 0.0),
        }
        kickoff_body = encode_state(command_metadata, initial_state)
        started = time.perf_counter()
        try:
            kickoff_response, kickoff_request_bytes, kickoff_response_bytes = post_binary(
                peer_urls[first_leader], "/aggregate-round", kickoff_body, args.timeout)
        except Exception as exc:
            if not args.drop_farm:
                raise
            if "simulated_worker_dropout" not in str(exc):
                raise
            event_root = output_dir / "node-events"
            completed = []
            for event_path in event_root.glob(f"*/{run_id}/round-*.json"):
                try:
                    event = json.loads(event_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if event.get("status") == "committed":
                    completed.append(event)
            completed.sort(key=lambda row: row.get("round", 0))
            leader = select_aggregator(farms, args.drop_on_round)
            endpoint = "/aggregate-round" if args.drop_farm == leader else "/fit"
            artifact = build_dropout_artifact(
                architecture="rotating", run_id=run_id, partition=args.partition,
                algorithm=args.algorithm, aggregation_rule=args.aggregation_rule,
                farms=farms, completed_rounds=completed,
                failed_round=args.drop_on_round, failed_farm=args.drop_farm,
                last_committed_model_version=max(
                    (row.get("model_version", 0) for row in completed), default=0),
                error=f"{args.drop_farm} returned HTTP 503 on {endpoint} for round {args.drop_on_round}",
                failure_detail=str(exc), config=dict(config, partition=args.partition,
                    algorithm=args.algorithm, aggregation_rule=args.aggregation_rule),
                logs=[artifact_reference(log_dir / f"{farm}.log", ROOT) for farm in farms])
            artifact_path = output_dir / f"dropout-rotating-{run_id}.json"
            artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
            print(f"Expected worker dropout recorded: {artifact_path}", flush=True)
            return
        first_ack = json.loads(kickoff_response.decode("utf-8"))
        if first_ack.get("status") != "committed" or first_ack.get("round") != 1:
            raise RuntimeError(f"first aggregator returned invalid acknowledgment: {first_ack}")

        rounds = []
        for farm in farms:
            farm_events = get_json(peer_urls[farm] + f"/events?run_id={run_id}", args.timeout)
            rounds.extend(farm_events.get("events", []))
        rounds.sort(key=lambda row: row["round"])
        if len(rounds) != config["rounds"]:
            raise RuntimeError(f"round chain stopped at {len(rounds)}/{config['rounds']} rounds")
        for index, row in enumerate(rounds, start=1):
            expected_leader = select_aggregator(farms, index)
            if row["round"] != index or row["aggregator_id"] != expected_leader:
                raise RuntimeError(f"round {index} has invalid leader/version ordering")
            if row["model_version"] != index or row["participants"] != farms:
                raise RuntimeError(f"round {index} has invalid version or participant set")

        final_leader = select_aggregator(farms, config["rounds"])
        model_metadata, global_state = get_model(
            peer_urls[final_leader] + f"/model?run_id={run_id}", args.timeout)
        if model_metadata.get("model_version") != config["rounds"]:
            raise RuntimeError("final model version does not match configured rounds")
        model = build_model(architecture, len(summary["classes"]))
        model.load_state_dict(global_state, strict=True)
        device = torch.device(config.get("device", "cpu"))
        model.to(device)
        test_loader = loader(Path(config["dataset"]), data_dir / "test.json",
                             config["image_size"], config["batch_size"])
        test_metrics = evaluate(model, test_loader, device, len(summary["classes"]))
        elapsed = time.perf_counter() - started
        result = {
            "run_id": run_id, "transport": "direct_http_rotating_aggregator",
            "architecture": architecture, "algorithm": args.algorithm,
            "aggregation_rule": args.aggregation_rule, "partition": args.partition,
            "farms": farms, "rounds": rounds,
            "global_test": test_metrics,
            "network_entity_body_bytes": sum(row["network_entity_body_bytes_total"]
                                              for row in rounds),
            "bootstrap_http_request_body_bytes": kickoff_request_bytes,
            "bootstrap_http_response_body_bytes": kickoff_response_bytes,
            "elapsed_seconds": elapsed,
            "communication_scope": "rotating peer HTTP entity-body bytes across fit, commit, and leader handoff messages; excludes HTTP headers/TCP framing, launcher bootstrap, event collection, and final model artifact download",
            "config": dict(config, run_id=run_id, partition=args.partition,
                           algorithm=args.algorithm, aggregation_rule=args.aggregation_rule,
                           peer_urls=peer_urls),
        }
        result_path = output_dir / f"rotating-{args.algorithm}-{args.partition}-{run_id}.json"
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        model_path = output_dir / f"rotating-{args.algorithm}-{run_id}.pt"
        torch.save(global_state, model_path)
        (output_dir / f"config-{run_id}.json").write_text(
            json.dumps(result["config"], indent=2), encoding="utf-8")

        report = [
            "# Rotating-aggregator CNN smoke run", "",
            f"- Run ID: `{run_id}`.",
            f"- Elected leaders: {', '.join(row['aggregator_id'] for row in rounds)}.",
            f"- Completed rounds: {len(rounds)}/{config['rounds']}; all {len(farms)} farms participated in each round.",
            f"- Test samples: {test_metrics['samples']}; accuracy: {test_metrics['accuracy']:.4f}; macro-F1: {test_metrics['macro_f1']:.4f}.",
            f"- Peer protocol HTTP entity-body bytes: {result['network_entity_body_bytes']:,}.",
            f"- Launcher bootstrap request/response: {kickoff_request_bytes:,}/{kickoff_response_bytes:,} bytes (reported separately).",
            f"- Elapsed time from first-round kickoff through model evaluation: {elapsed:.2f} s.", "",
            "| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |",
            "|---:|---|---:|---|---:|---:|",
        ]
        for row in rounds:
            report.append(f"| {row['round']} | {row['aggregator_id']} | {row['model_version']} | {', '.join(row['participants'])} | {row['network_entity_body_bytes_total']:,} | {row['round_seconds']:.2f} |")
        report += [
            "", "## Scope and limits", "",
            "Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.",
            "", "## Artifacts", "",
            f"- Result JSON: `{artifact_reference(result_path, ROOT)}`.",
            f"- Global model state: `{artifact_reference(model_path, ROOT)}`.",
            f"- Worker logs and health snapshot: `{artifact_reference(log_dir, ROOT)}`.",
            "- Per-farm round journals: `node-events/<farm>/<run-id>/`.", "",
        ]
        (output_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
        print(f"Rotating result: {result_path}", flush=True)
        print(f"Rotating report: {output_dir / 'REPORT.md'}", flush=True)
    finally:
        for _farm, _url, process, _log in workers:
            if process.poll() is None:
                process.terminate()
        for _farm, _url, process, _log in workers:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
