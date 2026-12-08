"""Farm HTTP node that rotates the temporary model-aggregation role by round."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import torch

from federated.communication.http.http_coordinator import verify_model_state
from federated.communication.http.http_protocol import validate_fit_result
from federated.communication.http.http_worker import FarmRuntime, MAX_MESSAGE_BYTES
from federated.experiments.failure_injection import make_dropout_plan, should_drop_fit
from federated.learning.model import ARCHITECTURES, build_model
from federated.communication.rotating.rotating_protocol import (select_aggregator,
                                         validate_round_command,
                                         validate_version_commit)
from federated.learning.run_experiment import (aggregate_states, evaluate, loader,
                                      save_checkpoint)
from federated.communication.serialization import decode_state, encode_state
from federated.monitoring.http_status import HttpRoundStatus


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in state.items():
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return "sha256:" + digest.hexdigest()


def post_binary(url: str, path: str, body: bytes, timeout: float) -> tuple[bytes, int, int]:
    request = Request(url + path, data=body,
                      headers={"Content-Type": "application/vnd.numpy.npz+json",
                               "Accept": "application/vnd.numpy.npz+json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read()
            return payload, len(body), len(payload)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"peer {url}{path} returned HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, OSError, URLError) as exc:
        raise TimeoutError(f"peer request to {url}{path} failed: {exc}") from exc


def post_json(url: str, path: str, payload: dict, timeout: float) -> tuple[dict, int, int]:
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    request = Request(url + path, data=body,
                      headers={"Content-Type": "application/json",
                               "Accept": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read()
        return json.loads(response_body.decode("utf-8")), len(body), len(response_body)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"peer {url}{path} returned HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, OSError, URLError, json.JSONDecodeError) as exc:
        raise TimeoutError(f"peer request to {url}{path} failed: {exc}") from exc


class RotatingFarmRuntime:
    def __init__(self, *, farm_id: str, farms: list[str], peer_urls: dict[str, str],
                 config: dict, partition_name: str, data_dir: Path,
                 output_dir: Path, timeout: float = 120.0, status_dir: Path | None = None):
        if len(farms) < 2 or farm_id not in farms:
            raise ValueError("rotating aggregation requires this farm and at least one peer")
        if set(peer_urls) != set(farms) or any(not peer_urls[farm] for farm in farms):
            raise ValueError("peer URLs must be provided for every farm in the roster")
        self.farm_id = farm_id
        self.farms = list(farms)
        self.peer_urls = dict(peer_urls)
        self.config = config
        self.partition_name = partition_name
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.timeout = timeout
        self.status_dir = status_dir
        self.architecture = config.get("architecture", "leaf_cnn")
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown CNN architecture: {self.architecture}")
        partition = json.loads((data_dir / f"partition-{partition_name}.json").read_text(encoding="utf-8"))
        clients = {item["client_id"]: item for item in partition["clients"]}
        if list(clients) != self.farms or farm_id not in clients:
            raise ValueError("farm roster/order must match the prepared partition")
        self.expected_samples = {farm: len(clients[farm]["train_indices"]) for farm in farms}
        self.worker = FarmRuntime(
            farm_id=farm_id, config=config, partition_name=partition_name,
            data_dir=data_dir, checkpoint_dir=output_dir / "worker-checkpoints",
            architecture=self.architecture)
        self.classes = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))["classes"]
        self.committed_round: dict[str, int] = defaultdict(int)
        self.commit_digest: dict[str, str] = {}
        self.global_state: dict[str, dict[str, torch.Tensor]] = {}
        self.global_model_version: dict[str, int] = {}
        self.round_events: dict[str, list[dict]] = defaultdict(list)
        self._run_locks: dict[str, threading.RLock] = defaultdict(threading.RLock)
        self._locks_guard = threading.Lock()

    def _lock_for(self, run_id: str) -> threading.RLock:
        with self._locks_guard:
            return self._run_locks[run_id]

    @property
    def sample_count(self) -> int:
        return self.worker.sample_count

    def health(self) -> dict:
        return {"status": "ready", "farm_id": self.farm_id,
                "farms": self.farms, "partition": self.partition_name,
                "architecture": self.architecture,
                "local_train_samples": self.sample_count,
                "role": "farm_and_round_robin_aggregator"}

    def fit(self, body: bytes) -> bytes:
        return self.worker.fit(body)

    def commit(self, metadata: dict) -> dict:
        run_id = metadata.get("run_id") if isinstance(metadata, dict) else None
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("commit requires a run_id")
        run_lock = self._lock_for(run_id)
        with run_lock:
            last = self.committed_round[run_id]
            applied = validate_version_commit(
                metadata, farm_id=self.farm_id, farms=self.farms,
                last_committed_round=last, last_commit_digest=self.commit_digest.get(run_id))
            if applied:
                self.committed_round[run_id] = int(metadata["round"])
                self.commit_digest[run_id] = metadata["model_digest"]
            return {"status": "committed" if applied else "already_committed",
                    "farm_id": self.farm_id, "run_id": run_id,
                    "model_version": self.committed_round[run_id],
                    "model_digest": self.commit_digest[run_id]}

    def events(self, run_id: str) -> list[dict]:
        return list(self.round_events.get(run_id, []))

    def model(self, run_id: str) -> bytes:
        if run_id not in self.global_state:
            raise ValueError("this farm has not aggregated a model for that run")
        round_number = self.global_model_version.get(run_id)
        if round_number != self.committed_round[run_id]:
            raise ValueError("this farm's last aggregated model is older than its committed version")
        return encode_state({"schema_version": 1, "message_type": "model_snapshot",
                             "run_id": run_id, "model_version": round_number,
                             "farm_id": self.farm_id}, self.global_state[run_id])

    def _validate_run_settings(self, metadata: dict) -> None:
        if metadata.get("partition") != self.partition_name:
            raise ValueError("run partition does not match this farm")
        if metadata.get("architecture") != self.architecture:
            raise ValueError("run architecture does not match this farm")
        if metadata.get("peer_urls") != self.peer_urls:
            raise ValueError("peer URL roster differs from this node's run configuration")
        if metadata.get("algorithm") not in {"fedavg", "fedprox"}:
            raise ValueError("algorithm must be fedavg or fedprox")
        if metadata.get("aggregation_rule") not in {"sample_weighted", "equal_client"}:
            raise ValueError("unsupported aggregation rule")
        for key in ("local_epochs", "total_rounds"):
            value = metadata.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if metadata["round"] > metadata["total_rounds"]:
            raise ValueError("round exceeds the configured run length")
        for key, minimum, strict in (("learning_rate", 0.0, True), ("mu", 0.0, False)):
            value = metadata.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < minimum or (strict and value == minimum)):
                raise ValueError(f"{key} must be finite and {'positive' if strict else 'non-negative'}")

    def aggregate_round(self, body: bytes) -> dict:
        metadata, initial_state = decode_state(body)
        run_id = metadata.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("aggregate-round command requires a run_id")
        run_lock = self._lock_for(run_id)
        with run_lock:
            validate_round_command(metadata, farm_id=self.farm_id, farms=self.farms,
                                   last_committed_round=self.committed_round[run_id])
            self._validate_run_settings(metadata)
            reference = build_model(self.architecture, len(self.classes)).state_dict()
            verify_model_state(initial_state, reference, self.farm_id)
            round_number = metadata["round"]
            started = time.perf_counter()
            status = HttpRoundStatus(self.status_dir, run_id, round_number, leader=self.farm_id)
            received = {}
            network_bytes = {"fit_request": 0, "fit_response": 0,
                             "commit_request": 0, "commit_response": 0,
                             "handoff_request": 0, "handoff_response": 0}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.farms)) as executor:
                futures = {}
                for farm in self.farms:
                    instruction = {"schema_version": 1, "message_type": "fit_instruction",
                                   "run_id": run_id, "round": round_number,
                                   "model_version": round_number - 1, "farm_id": farm,
                                   "partition": self.partition_name,
                                   "architecture": self.architecture,
                                   "algorithm": metadata["algorithm"],
                                   "aggregation_rule": metadata["aggregation_rule"],
                                   "local_epochs": metadata["local_epochs"],
                                   "learning_rate": metadata["learning_rate"], "mu": metadata["mu"]}
                    request_body = encode_state(instruction, initial_state)
                    if farm == self.farm_id:
                        future = executor.submit(self.worker.fit, request_body)
                    else:
                        future = executor.submit(post_binary, self.peer_urls[farm], "/fit",
                                                 request_body, self.timeout)
                    futures[future] = farm

                errors = {}
                for future in concurrent.futures.as_completed(futures):
                    farm = futures[future]
                    try:
                        result = future.result()
                        if farm == self.farm_id:
                            response_body = result
                        else:
                            response_body, request_size, response_size = result
                            network_bytes["fit_request"] += request_size
                            network_bytes["fit_response"] += response_size
                        fit_metadata, state = decode_state(response_body)
                        validate_fit_result(fit_metadata, run_id=run_id,
                                            round_number=round_number,
                                            model_version=round_number - 1, farm_id=farm,
                                            architecture=self.architecture,
                                            aggregation_rule=metadata["aggregation_rule"])
                        if fit_metadata["sample_count"] != self.expected_samples[farm]:
                            raise ValueError(f"{farm} returned an unexpected local sample count")
                        training_seconds = fit_metadata.get("training_seconds")
                        if (isinstance(training_seconds, bool)
                                or not isinstance(training_seconds, (int, float))
                                or not math.isfinite(training_seconds) or training_seconds < 0):
                            raise ValueError(f"{farm} returned invalid training time")
                        verify_model_state(state, initial_state, farm)
                        received[farm] = (fit_metadata, state)
                    except Exception as exc:
                        errors[farm] = str(exc)
                    status.update(accepted_farms=sorted(received), failures=errors)
                if errors:
                    status.update(phase="failed", event=f"Round {round_number} aborted before aggregation")
                    detail = "; ".join(f"{farm}: {error}" for farm, error in errors.items())
                    raise RuntimeError("fit barrier failed: " + detail)

            status.update(phase="aggregating", event=f"Round {round_number}: aggregating farm updates")
            states = [received[farm][1] for farm in self.farms]
            counts = [received[farm][0]["sample_count"] for farm in self.farms]
            global_state = aggregate_states(states, counts, metadata["aggregation_rule"])
            device = torch.device(self.config.get("device", "cpu"))
            model = build_model(self.architecture, len(self.classes)).to(device)
            model.load_state_dict(global_state, strict=True)
            validation_loader = loader(
                Path(self.config["dataset"]), self.data_dir / "validation.json",
                self.config["image_size"], self.config["batch_size"])
            validation = evaluate(model, validation_loader, device, len(self.classes))
            digest = state_digest(global_state)
            commit_message = {"schema_version": 1, "message_type": "round_commit",
                              "run_id": run_id, "round": round_number,
                              "model_version": round_number,
                              "aggregator_id": self.farm_id, "sender_id": self.farm_id,
                              "farms": self.farms, "model_digest": digest}
            for farm in self.farms:
                if farm == self.farm_id:
                    acknowledgment = self.commit(commit_message)
                else:
                    acknowledgment, request_size, response_size = post_json(
                        self.peer_urls[farm], "/commit", commit_message, self.timeout)
                    network_bytes["commit_request"] += request_size
                    network_bytes["commit_response"] += response_size
                expected_ack = {"farm_id": farm, "run_id": run_id,
                                "model_version": round_number, "model_digest": digest}
                if any(acknowledgment.get(key) != value for key, value in expected_ack.items()):
                    raise ValueError(f"{farm} returned an incompatible commit acknowledgment")

            self.global_state[run_id] = {key: value.detach().cpu().clone()
                                         for key, value in global_state.items()}
            self.global_model_version[run_id] = round_number
            next_leader = (select_aggregator(self.farms, round_number + 1)
                           if round_number < metadata["total_rounds"] else None)
            event = {
                "run_id": run_id, "round": round_number,
                "previous_model_version": round_number - 1,
                "model_version": round_number, "aggregator_id": self.farm_id,
                "next_aggregator_id": next_leader, "status": "committed",
                "participants": list(self.farms), "sample_count": sum(counts),
                "aggregation_rule": metadata["aggregation_rule"],
                "model_digest": digest, "validation": validation,
                "worker_training_seconds": {
                    farm: received[farm][0]["training_seconds"] for farm in self.farms},
                "network_entity_body_bytes": network_bytes,
                "network_entity_body_bytes_total": sum(network_bytes.values()),
                "communication_scope": "peer HTTP entity bodies; excludes HTTP headers, TCP/IP framing, launcher bootstrap, and local leader training",
                "round_seconds": time.perf_counter() - started,
                "handoff_seconds": 0.0,
            }
            checkpoint_config = dict(metadata, run_id=run_id, round=round_number,
                                     model_version=round_number, aggregator_id=self.farm_id,
                                     model_digest=digest)
            save_checkpoint(self.output_dir / "global-checkpoints" / self.farm_id / run_id
                            / f"round-{round_number:04d}.ckpt", model=model,
                            architecture=self.architecture, round_number=round_number,
                            run_config=checkpoint_config)
            self._store_event(event)
            status.commit(event, {farm: received[farm][0]["training_loss"] for farm in self.farms})

            if next_leader is not None:
                status.update(event=f"Round {round_number} committed · passing model to {next_leader}")
                next_metadata = dict(metadata, round=round_number + 1,
                                     model_version=round_number,
                                     aggregator_id=next_leader,
                                     sender_id=self.farm_id)
                next_body = encode_state(next_metadata, global_state)
                handoff_started = time.perf_counter()
                # A downstream leader must be able to send this node its next
                # version commit while this handler waits for the chain result.
                run_lock.release()
                try:
                    response_body, request_size, response_size = post_binary(
                        self.peer_urls[next_leader], "/aggregate-round", next_body, self.timeout)
                    acknowledgment = json.loads(response_body.decode("utf-8"))
                    if (acknowledgment.get("status") != "committed"
                            or acknowledgment.get("round") != round_number + 1
                            or acknowledgment.get("aggregator_id") != next_leader):
                        raise ValueError("next aggregator returned an invalid round acknowledgment")
                    network_bytes["handoff_request"] = request_size
                    network_bytes["handoff_response"] = response_size
                    event["handoff_seconds"] = time.perf_counter() - handoff_started
                except Exception as exc:
                    event["handoff_error"] = str(exc)
                    event["handoff_seconds"] = time.perf_counter() - handoff_started
                    self._store_event(event)
                    raise
                finally:
                    run_lock.acquire()
                event["network_entity_body_bytes_total"] = sum(network_bytes.values())
                event["network_entity_body_bytes"] = network_bytes
                self._store_event(event)
            return event

    def _store_event(self, event: dict) -> None:
        run_id = event["run_id"]
        rounds = self.round_events[run_id]
        existing = next((index for index, row in enumerate(rounds)
                         if row["round"] == event["round"]), None)
        snapshot = json.loads(json.dumps(event, allow_nan=False))
        if existing is None:
            rounds.append(snapshot)
        else:
            rounds[existing] = snapshot
        rounds.sort(key=lambda row: row["round"])
        path = self.output_dir / "node-events" / self.farm_id / run_id / f"round-{event['round']:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(snapshot, indent=2, allow_nan=False), encoding="utf-8")


def make_handler(runtime: RotatingFarmRuntime, on_dropout: Callable[[dict], None] | None = None):
    class RotatingNodeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RotatingFarmHTTP/1.0"

        def log_message(self, fmt, *args):
            print(f"[{runtime.farm_id}] " + (fmt % args), flush=True)

        def _read_body(self) -> bytes:
            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length or "0")
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length <= 0:
                raise ValueError("request body is required")
            if length > MAX_MESSAGE_BYTES:
                raise OverflowError("request body is too large")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("request body ended before Content-Length")
            return body

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self._send(status, "application/json; charset=utf-8", body)

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, OverflowError):
                status = 413
            elif isinstance(exc, ValueError):
                status = 400
            elif isinstance(exc, TimeoutError):
                status = 504
            else:
                status = 502
            self._send_json(status, {"error": type(exc).__name__, "detail": str(exc)})

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/health":
                self._send_json(200, runtime.health())
                return
            run_id = query.get("run_id", [""])[0]
            if parsed.path == "/events":
                self._send_json(200, {"farm_id": runtime.farm_id,
                                      "events": runtime.events(run_id)})
                return
            if parsed.path == "/model":
                try:
                    self._send(200, "application/vnd.numpy.npz+json",
                               runtime.model(run_id))
                except Exception as exc:
                    self._handle_error(exc)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
            path = urlparse(self.path).path
            try:
                body = self._read_body()
                if path in {"/fit", "/aggregate-round"}:
                    dropout_plan = getattr(runtime, "dropout_plan", None)
                    if dropout_plan is not None:
                        metadata, _state = decode_state(body)
                        if should_drop_fit(runtime.farm_id, metadata.get("round"), dropout_plan):
                            if on_dropout is not None:
                                on_dropout(metadata)
                            self._send_json(503, {"error": "simulated_worker_dropout",
                                                  "farm_id": runtime.farm_id,
                                                  "round": metadata.get("round")})
                            threading.Thread(target=self.server.shutdown, daemon=True).start()
                            return
                    if path == "/fit":
                        response = runtime.fit(body)
                    else:
                        result = runtime.aggregate_round(body)
                        self._send_json(200, result)
                        return
                    self._send(200, "application/vnd.numpy.npz+json", response)
                    return
                if path == "/commit":
                    metadata = json.loads(body.decode("utf-8"))
                    self._send_json(200, runtime.commit(metadata))
                    return
                self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._handle_error(exc)

    return RotatingNodeHandler


def parse_peer(value: str) -> tuple[str, str]:
    farm, separator, address = value.partition("=")
    if not separator or not farm or not address.startswith(("http://", "https://")):
        raise ValueError("peer must have the form farm-id=http://host:port")
    return farm, address.rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm", required=True)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-architecture-smoke.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--peer", action="append", required=True, metavar="FARM=URL")
    parser.add_argument("--output-dir", type=Path,
                        help="node-local run artifacts; defaults to config output_dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--status-dir", type=Path, help="optional local dashboard telemetry directory")
    parser.add_argument("--simulate-drop-on-round", type=int,
                        help="test hook: return HTTP 503 and stop this farm on that round")
    args = parser.parse_args()
    if args.simulate_drop_on_round is not None and args.simulate_drop_on_round <= 0:
        parser.error("--simulate-drop-on-round must be positive")
    config_path = args.config if args.config.is_absolute() else Path(__file__).resolve().parents[3] / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[3]
    for key in ("dataset", "output_dir"):
        path = Path(config[key])
        config[key] = str(path if path.is_absolute() else root / path)
    artifact_dir = args.output_dir or Path(config["output_dir"])
    if not artifact_dir.is_absolute():
        artifact_dir = root / artifact_dir
    try:
        peer_pairs = [parse_peer(value) for value in args.peer]
    except ValueError as exc:
        parser.error(str(exc))
    if len(dict(peer_pairs)) != len(peer_pairs):
        parser.error("farm peer IDs must be unique")
    peer_urls = dict(peer_pairs)
    farms = list(peer_urls)
    if args.farm not in farms:
        parser.error("--farm must appear in the --peer roster")
    data_dir = Path(config["output_dir"]) / "data"
    runtime = RotatingFarmRuntime(
        farm_id=args.farm, farms=farms, peer_urls=peer_urls, config=config,
        partition_name=args.partition, data_dir=data_dir,
        output_dir=artifact_dir, timeout=args.timeout, status_dir=args.status_dir)
    runtime.dropout_plan = make_dropout_plan(
        args.farm if args.simulate_drop_on_round is not None else None,
        args.simulate_drop_on_round)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime, runtime.worker.record_dropout))
    runtime.worker.start_status(args.status_dir)
    print(f"{args.farm} ready for rotating rounds at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.worker.stop_status()


if __name__ == "__main__":
    main()
