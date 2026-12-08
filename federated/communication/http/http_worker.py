"""Farm-local CNN worker exposing one direct HTTP fit endpoint."""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

from federated.communication.http.http_protocol import validate_fit_instruction
from federated.experiments.failure_injection import make_dropout_plan, should_drop_fit
from federated.learning.model import ARCHITECTURES, build_model
from federated.learning.run_experiment import loader, save_checkpoint, seed_everything, train_local
from federated.communication.serialization import decode_state, encode_state
from federated.monitoring.live_status import StatusReporter


MAX_MESSAGE_BYTES = 256 * 1024 * 1024


class FarmRuntime:
    def __init__(self, *, farm_id: str, config: dict, partition_name: str,
                 data_dir: Path, checkpoint_dir: Path, architecture: str):
        self.farm_id = farm_id
        self.config = config
        self.partition_name = partition_name
        self.data_dir = data_dir
        self.checkpoint_dir = checkpoint_dir
        self.architecture = architecture
        self.root = Path(config["dataset"])
        summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
        self.classes = summary["classes"]
        partition = json.loads((data_dir / f"partition-{partition_name}.json").read_text(encoding="utf-8"))
        clients = {client["client_id"]: client for client in partition["clients"]}
        if farm_id not in clients:
            raise ValueError(f"farm {farm_id!r} is absent from partition {partition_name!r}")
        self.client = clients[farm_id]
        self.farm_index = list(clients).index(farm_id)
        self.lock = threading.Lock()
        self.last_round_by_run: dict[str, int] = {}
        self.optimizer_states: dict[tuple[str, str], dict] = {}
        self.status: StatusReporter | None = None

    @property
    def sample_count(self) -> int:
        return len(self.client["train_indices"])

    def start_status(self, directory: Path | None) -> None:
        if directory is not None:
            self.status = StatusReporter(directory / "workers" / f"{self.farm_id}.json",
                                         farm_id=self.farm_id, samples=self.sample_count,
                                         status="running", phase="ready", event="Waiting for a round")
            self.status.start_heartbeat()

    def stop_status(self) -> None:
        if self.status is not None:
            self.status.stop_heartbeat()
            if self.status.snapshot()["phase"] != "dropped":
                self.status.update(status="stopped", phase="stopped", event="Worker process closed")

    def record_dropout(self, metadata: dict) -> None:
        if self.status is not None:
            self.status.update(status="stopped", phase="dropped", run_id=metadata.get("run_id"),
                               round=metadata["round"], event=f"HTTP 503 · round {metadata['round']}")

    def fit(self, message: bytes) -> bytes:
        with self.lock:
            metadata, global_state = decode_state(message)
            run_id = metadata.get("run_id")
            last_round = self.last_round_by_run.get(run_id, 0)
            validate_fit_instruction(metadata, farm_id=self.farm_id,
                                     partition=self.partition_name,
                                     architecture=self.architecture,
                                     last_completed_round=last_round)
            model = build_model(self.architecture, len(self.classes))
            try:
                model.load_state_dict(global_state, strict=True)
            except (RuntimeError, KeyError) as exc:
                raise ValueError(f"global model state is incompatible: {exc}") from exc
            optimizer = torch.optim.Adam(model.parameters(), lr=float(metadata["learning_rate"]))
            optimizer_key = (run_id, metadata["algorithm"])
            previous_optimizer = self.optimizer_states.get(optimizer_key)
            if previous_optimizer is not None:
                optimizer.load_state_dict(previous_optimizer)
            seed_everything(self.config["seed"] + int(metadata["round"]) * 100 + self.farm_index,
                            self.config.get("torch_threads", 2))
            farm_loader = loader(self.root, self.data_dir / "train.json",
                                 self.config["image_size"], self.config["batch_size"],
                                 self.client["train_indices"], shuffle=True)
            algorithm = metadata["algorithm"]
            round_number = int(metadata["round"])
            epochs = metadata["local_epochs"]
            status = self.status
            steps_per_epoch = len(farm_loader)
            if status is not None:
                status.update(phase="training", run_id=run_id, round=round_number,
                              epoch=0, local_epochs=epochs, event="Training on local images")

            def on_batch(completed: int, _total: int) -> None:
                if status is not None and completed % steps_per_epoch == 0:
                    status.update(epoch=completed // steps_per_epoch)

            started = time.perf_counter()
            local_loss = train_local(
                model, farm_loader, torch.device("cpu"), metadata["local_epochs"],
                metadata["learning_rate"],
                global_state if algorithm == "fedprox" else None,
                metadata["mu"] if algorithm == "fedprox" else 0.0,
                optimizer=optimizer, progress_callback=on_batch if status is not None else None)
            training_seconds = time.perf_counter() - started
            optimizer_state = optimizer.state_dict()
            self.optimizer_states[optimizer_key] = optimizer_state
            self.last_round_by_run[run_id] = int(metadata["round"])
            checkpoint_config = dict(metadata, partition=self.partition_name,
                                     farm_id=self.farm_id, training_loss=local_loss)
            checkpoint_path = (self.checkpoint_dir / self.farm_id / algorithm / run_id
                               / f"round-{int(metadata['round']):04d}.ckpt")
            save_checkpoint(checkpoint_path, model=model, architecture=self.architecture,
                            round_number=int(metadata["round"]), run_config=checkpoint_config,
                            optimizer_state=optimizer_state, farm_id=self.farm_id)
            response = {
                "schema_version": 1,
                "message_type": "fit_result",
                "run_id": run_id,
                "round": int(metadata["round"]),
                "model_version": int(metadata["model_version"]),
                "farm_id": self.farm_id,
                "architecture": self.architecture,
                "aggregation_rule": metadata["aggregation_rule"],
                "sample_count": self.sample_count,
                "training_loss": local_loss,
                "training_seconds": training_seconds,
            }
            body = encode_state(response, model.state_dict())
            if status is not None:
                status.update(phase="reported", event="Local update ready", training_loss=local_loss)
            return body


def make_handler(runtime: FarmRuntime, on_dropout: Callable[[dict], None] | None = None):
    class WorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "FederatedFarmHTTP/1.0"

        def log_message(self, fmt, *args):
            print(f"[{runtime.farm_id}] " + (fmt % args), flush=True)

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
            if urlparse(self.path).path != "/health":
                self._send_json(404, {"error": "not_found"})
                return
            self._send_json(200, {"status": "ready", "farm_id": runtime.farm_id,
                                  "partition": runtime.partition_name,
                                  "architecture": runtime.architecture,
                                  "local_train_samples": runtime.sample_count})

        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
            if urlparse(self.path).path != "/fit":
                self._send_json(404, {"error": "not_found"})
                return
            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length or "0")
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if length <= 0:
                self._send_json(400, {"error": "request_body_required"})
                return
            if length > MAX_MESSAGE_BYTES:
                self._send_json(413, {"error": "request_body_too_large"})
                return
            try:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("request body ended before Content-Length")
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
                response = runtime.fit(body)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": "invalid_fit_instruction", "detail": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"error": "worker_training_error", "detail": str(exc)})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.numpy.npz+json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    return WorkerHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_worker(farm_id: str, config_path: Path, partition: str, host: str,
                 port: int, architecture: str | None, data_dir: Path | None,
                 checkpoint_dir: Path | None, simulate_drop_on_round: int | None = None,
                 status_dir: Path | None = None) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected_architecture = architecture or config.get("architecture", "leaf_cnn")
    if selected_architecture not in ARCHITECTURES:
        raise SystemExit(f"unknown architecture {selected_architecture!r}")
    actual_data_dir = data_dir or Path(config["output_dir"]) / "data"
    actual_checkpoint_dir = checkpoint_dir or Path("federated/results/http-validation/workers")
    runtime = FarmRuntime(farm_id=farm_id, config=config, partition_name=partition,
                          data_dir=actual_data_dir, checkpoint_dir=actual_checkpoint_dir,
                          architecture=selected_architecture)
    runtime.dropout_plan = make_dropout_plan(
        farm_id if simulate_drop_on_round is not None else None, simulate_drop_on_round)
    server = ReusableThreadingHTTPServer((host, port), make_handler(runtime, runtime.record_dropout))
    runtime.start_status(status_dir)
    print(f"HTTP_FARM_READY farm={farm_id} host={host} port={port} "
          f"samples={runtime.sample_count} partition={partition}", flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.stop_status()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm", required=True)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 only when the worker must accept LAN connections")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--status-dir", type=Path, help="optional local dashboard telemetry directory")
    parser.add_argument("--simulate-drop-on-round", type=int,
                        help="test hook: return HTTP 503 and stop this farm on that Fit round")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.simulate_drop_on_round is not None and args.simulate_drop_on_round <= 0:
        parser.error("--simulate-drop-on-round must be positive")
    serve_worker(args.farm, args.config, args.partition, args.host, args.port,
                 args.architecture, args.data_dir, args.checkpoint_dir,
                 args.simulate_drop_on_round, args.status_dir)


if __name__ == "__main__":
    main()
