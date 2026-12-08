"""Run synchronous CNN federated rounds over direct HTTP farm connections."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

from federated.communication.http.http_protocol import validate_fit_result
from federated.learning.model import ARCHITECTURES, build_model
from federated.learning.run_experiment import (aggregate_states, evaluate, loader,
                                      save_checkpoint, seed_everything)
from federated.communication.serialization import decode_state, encode_state
from federated.monitoring.http_status import HttpRoundStatus


def parse_worker(value: str) -> tuple[str, str]:
    farm_id, separator, address = value.partition("=")
    if not separator or not farm_id or not address.startswith(("http://", "https://")):
        raise ValueError("worker must have the form farm-id=http://host:port")
    return farm_id, address.rstrip("/")


def request_fit(base_url: str, body: bytes, timeout: float) -> tuple[bytes, int]:
    request = Request(base_url + "/fit", data=body,
                      headers={"Content-Type": "application/vnd.numpy.npz+json",
                               "Accept": "application/vnd.numpy.npz+json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"worker HTTP status was {response.status}")
            return response.read(), len(body)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"worker returned HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, OSError, URLError) as exc:
        raise TimeoutError(f"HTTP fit request to {base_url} failed: {exc}") from exc


def verify_model_state(received: dict[str, torch.Tensor], reference: dict[str, torch.Tensor],
                       farm_id: str) -> None:
    if list(received) != list(reference):
        raise ValueError(f"{farm_id} returned a different ordered model-state key list")
    for key, tensor in reference.items():
        actual = received[key]
        if actual.shape != tensor.shape or actual.dtype != tensor.dtype:
            raise ValueError(f"{farm_id} returned incompatible tensor {key!r}")
        if tensor.is_floating_point() and not torch.isfinite(actual).all():
            raise ValueError(f"{farm_id} returned non-finite tensor {key!r}")


def check_worker_health(farm_id: str, address: str, expected_samples: int,
                        partition: str, architecture: str, timeout: float) -> dict:
    try:
        with urlopen(address + "/health", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"health check failed for {farm_id} at {address}: {exc}") from exc
    expected = {"status": "ready", "farm_id": farm_id, "partition": partition,
                "architecture": architecture, "local_train_samples": expected_samples}
    differences = [key for key, value in expected.items() if payload.get(key) != value]
    if differences:
        raise ValueError(f"worker {farm_id} health mismatch in: {', '.join(differences)}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-http-validation.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted")
    parser.add_argument("--worker", action="append", default=[], metavar="FARM=URL",
                        help="repeat once per farm; defaults to loopback ports 8871 onward")
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="per-worker health/fit HTTP timeout in seconds")
    parser.add_argument("--rounds", type=int, help="override configured round count")
    parser.add_argument("--status-dir", type=Path, help="optional local dashboard telemetry directory")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/http-validation"))
    args = parser.parse_args()
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be finite and positive")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be at least one")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.rounds is not None:
        config["rounds"] = args.rounds
    architecture = config.get("architecture", "leaf_cnn")
    if architecture not in ARCHITECTURES:
        raise SystemExit(f"unknown architecture {architecture!r}")
    data_dir = Path(config["output_dir"]) / "data"
    dataset_root = Path(config["dataset"])
    data_summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    expected_split = config.get("split_seed", config["seed"])
    expected_partition_seed = config.get("partition_seed", config["seed"])
    if data_summary.get("split_seed", data_summary.get("seed")) != expected_split:
        raise SystemExit("prepared split seed differs from configuration; rerun prepare_data")
    if data_summary.get("partition_seed", data_summary.get("seed")) != expected_partition_seed:
        raise SystemExit("prepared partition seed differs from configuration; rerun prepare_data")
    partition = json.loads((data_dir / f"partition-{args.partition}.json").read_text(encoding="utf-8"))
    clients = partition["clients"]
    farms = [client["client_id"] for client in clients]
    if args.worker:
        try:
            worker_map = dict(parse_worker(item) for item in args.worker)
        except ValueError as exc:
            parser.error(str(exc))
        if len(worker_map) != len(args.worker) or set(worker_map) != set(farms):
            parser.error(f"provide exactly one --worker mapping for each farm: {farms}")
    else:
        worker_map = {farm: f"http://127.0.0.1:{8871 + index}" for index, farm in enumerate(farms)}
    for client in clients:
        check_worker_health(client["client_id"], worker_map[client["client_id"]],
                            len(client["train_indices"]), args.partition,
                            architecture, min(args.timeout, 10.0))

    seed_everything(config["seed"], config.get("torch_threads", 2))
    model = build_model(architecture, len(data_summary["classes"]))
    device = torch.device(config.get("device", "cpu"))
    model.to(device)
    global_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    validation_loader = loader(dataset_root, data_dir / "validation.json", config["image_size"],
                               config["batch_size"])
    run_id = uuid.uuid4().hex[:12]
    run_config = dict(config, run_id=run_id, partition=args.partition,
                      algorithm=args.algorithm, aggregation_rule=args.aggregation_rule,
                      transport="direct_http", worker_urls=worker_map)
    started_total = time.perf_counter()
    rounds = []
    communication_bytes = 0
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints" / run_id
    print(json.dumps({"event": "run_started", "run_id": run_id}), flush=True)

    for round_number in range(1, config["rounds"] + 1):
        round_started = time.perf_counter()
        status = HttpRoundStatus(args.status_dir, run_id, round_number)
        futures = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(farms)) as executor:
            for client in clients:
                farm = client["client_id"]
                command = {"schema_version": 1, "message_type": "fit_instruction",
                           "run_id": run_id, "round": round_number,
                           "model_version": round_number - 1, "farm_id": farm,
                           "partition": args.partition, "architecture": architecture,
                           "algorithm": args.algorithm,
                           "aggregation_rule": args.aggregation_rule,
                           "local_epochs": config["local_epochs"],
                           "learning_rate": config["learning_rate"],
                           "mu": config.get("fedprox_mu", 0.0)}
                body = encode_state(command, global_state)
                future = executor.submit(request_fit, worker_map[farm], body, args.timeout)
                futures[future] = (farm, len(client["train_indices"]))
            received = {}
            errors = {}
            for future in concurrent.futures.as_completed(futures):
                farm, expected_count = futures[future]
                try:
                    body, request_bytes = future.result()
                    metadata, state = decode_state(body)
                    validate_fit_result(metadata, run_id=run_id, round_number=round_number,
                                        model_version=round_number - 1, farm_id=farm,
                                        architecture=architecture,
                                        aggregation_rule=args.aggregation_rule)
                    if metadata["sample_count"] != expected_count:
                        raise ValueError(f"{farm} returned an unexpected sample count")
                    verify_model_state(state, global_state, farm)
                    received[farm] = (metadata, state, request_bytes + len(body))
                except Exception as exc:
                    errors[farm] = str(exc)
                status.update(accepted_farms=sorted(received), failures=errors)
            if errors:
                status.update(phase="failed", event=f"Round {round_number} aborted before aggregation")
                detail = "; ".join(f"{farm}: {error}" for farm, error in errors.items())
                raise RuntimeError(f"round {round_number} aborted before aggregation: " + detail)

        status.update(phase="aggregating", event=f"Round {round_number}: aggregating farm updates")
        ordered = sorted(received)
        states = [received[farm][1] for farm in ordered]
        sample_counts = [received[farm][0]["sample_count"] for farm in ordered]
        global_state = aggregate_states(states, sample_counts, args.aggregation_rule)
        model.load_state_dict(global_state, strict=True)
        validation = evaluate(model, validation_loader, device, len(data_summary["classes"]))
        round_payload = sum(received[farm][2] for farm in ordered)
        communication_bytes += round_payload
        row = {"round": round_number, "model_version": round_number,
               "participants": ordered, "sample_count": sum(sample_counts),
               "status": "complete", "aggregation_rule": args.aggregation_rule,
               "validation": validation,
               "worker_training_seconds": {farm: received[farm][0]["training_seconds"] for farm in ordered},
               "http_entity_body_bytes": round_payload,
               "round_seconds": time.perf_counter() - round_started}
        rounds.append(row)
        save_checkpoint(checkpoint_dir / f"round-{round_number:04d}.ckpt",
                        model=model, architecture=architecture, round_number=round_number,
                        run_config=run_config)
        status.commit(row, {farm: received[farm][0]["training_loss"] for farm in ordered})
        print(json.dumps({"round": round_number, "participants": ordered,
                          "payload_bytes": round_payload,
                          "round_seconds": row["round_seconds"],
                          "validation_accuracy": validation["accuracy"]}), flush=True)

    test_loader = loader(dataset_root, data_dir / "test.json", config["image_size"], config["batch_size"])
    test_metrics = evaluate(model, test_loader, device, len(data_summary["classes"]))
    per_farm_test = {}
    for client in clients:
        per_farm_test[client["client_id"]] = evaluate(
            model, loader(dataset_root, data_dir / "test.json", config["image_size"],
                          config["batch_size"], client["test_indices"]),
            device, len(data_summary["classes"]))
    result = {"run_id": run_id, "config": run_config,
              "architecture": architecture, "class_count": len(data_summary["classes"]),
              "partition": args.partition, "algorithm": args.algorithm,
              "aggregation_rule": args.aggregation_rule,
              "transport": "direct_http", "rounds": rounds,
              "global_test": test_metrics, "per_farm_test": per_farm_test,
              "communication_entity_body_bytes": communication_bytes,
              "communication_scope": "serialized FitIns and FitRes HTTP entity bodies; excludes HTTP headers and TCP/IP framing",
              "elapsed_seconds": time.perf_counter() - started_total}
    result_path = output_dir / f"http-{args.algorithm}-{args.partition}-{run_id}.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    torch.save(global_state, output_dir / f"http-{args.algorithm}-{run_id}.pt")
    save_checkpoint(checkpoint_dir / "final.ckpt", model=model, architecture=architecture,
                    round_number=config["rounds"], run_config=run_config)
    (output_dir / f"config-{run_id}.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "result": str(result_path),
                      "test_accuracy": test_metrics["accuracy"],
                      "test_macro_f1": test_metrics["macro_f1"],
                      "http_entity_body_bytes": communication_bytes,
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
