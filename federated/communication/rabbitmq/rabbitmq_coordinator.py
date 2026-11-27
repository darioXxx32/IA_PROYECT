"""Run real-model synchronous rounds with RabbitMQ workers and quorum handling."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import uuid
from datetime import datetime
from pathlib import Path

import pika
import torch

from federated.learning.model import ARCHITECTURES, build_model
from federated.data_prep.prepare_data import dirichlet_alpha, dirichlet_partition_name, load_partition
from federated.monitoring.live_status import StatusReporter, write_json_atomic
from federated.communication.rabbitmq.rabbitmq_connection import connection_parameters
from federated.learning.run_experiment import aggregate_states, evaluate, loader, seed_everything
from federated.communication.serialization import decode_state, encode_state


def wait_for_workers(connection, channel, result_queue: str, status: StatusReporter,
                     active: list[str], quorum: int, partition: str, architecture: str,
                     timeout: float) -> dict:
    """Wait for current readiness messages without spending any round time."""
    ready_messages = {}
    announced = None
    deadline = time.monotonic() + timeout if timeout else math.inf
    while True:
        now = time.monotonic()
        ready = {farm: record for farm, (observed, record) in ready_messages.items()
                 if now - observed <= 10.0}
        if set(ready) != announced:
            announced = set(ready)
            missing = [farm for farm in active if farm not in ready]
            event = f"Ready farms: {len(ready)}/{quorum}. Waiting for: {', '.join(missing) or 'none'}."
            status.update(phase="waiting_for_workers", status="waiting_for_workers",
                          ready_farms=sorted(ready), workers=ready, event=event)
            print(event, flush=True)
        if len(ready) >= quorum:
            return ready
        if now >= deadline:
            raise TimeoutError(f"Startup timeout: {len(ready)}/{quorum} compatible farms ready")

        method, _, body = channel.basic_get(result_queue, auto_ack=False)
        if method is None:
            connection.sleep(min(0.15, max(0, deadline - now)))
            continue
        try:
            if method.routing_key.startswith("worker.status."):
                record = json.loads(body)
                if isinstance(record, dict):
                    farm = record.get("farm_id")
                    if farm in active and method.routing_key == f"worker.status.{farm}":
                        if (record.get("phase") == "waiting_for_round"
                                and record.get("status") == "ready"
                                and record.get("partition") == partition
                                and record.get("architecture") == architecture):
                            ready_messages[farm] = (time.monotonic(), record)
                        else:
                            ready_messages.pop(farm, None)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        finally:
            channel.basic_ack(method.delivery_tag)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config.json"))
    partition_args = parser.add_mutually_exclusive_group()
    partition_args.add_argument("--partition", default="dirichlet_alpha_0.5")
    partition_args.add_argument("--dirichlet-alpha", type=dirichlet_alpha,
                                help="select a prepared Dirichlet alpha")
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--mu", type=float, help="FedProx coefficient for the local proximal penalty")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted",
                        help="how the coordinator combines accepted farm models")
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES),
                        help="all participating workers must use this architecture")
    parser.add_argument("--dropout", choices=("none", "farm-1", "farm-2", "farm-3"), default="none")
    parser.add_argument("--quorum", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--worker-wait-timeout", type=float,
                        help="Wait this many seconds for compatible workers before round one; 0 waits indefinitely")
    parser.add_argument("--rounds", type=int, help="override configured round count for a short smoke run")
    parser.add_argument("--local-epochs", type=int,
                        help="default epochs per farm and round; each farm may override this")
    parser.add_argument("--pass-number", type=int, help="name this run with this pass number; defaults to the next number today")
    parser.add_argument("--output-dir", type=Path, default=Path("federated/results/rabbitmq"))
    parser.add_argument("--status-dir", type=Path, default=Path("federated/results/live"))
    args = parser.parse_args(argv)
    if args.dirichlet_alpha is not None:
        args.partition = dirichlet_partition_name(args.dirichlet_alpha)
    if args.pass_number is not None and args.pass_number < 1:
        parser.error("--pass-number must be at least one")
    if args.worker_wait_timeout is not None and (
            not math.isfinite(args.worker_wait_timeout) or args.worker_wait_timeout < 0):
        parser.error("--worker-wait-timeout must be finite and nonnegative")
    params = connection_parameters()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.rounds is not None:
        if args.rounds < 1:
            parser.error("--rounds must be at least one")
        config["rounds"] = args.rounds
    if args.local_epochs is not None:
        if args.local_epochs < 1:
            parser.error("--local-epochs must be at least one")
        config["local_epochs"] = args.local_epochs
    if args.mu is not None:
        if args.algorithm != "fedprox" or not math.isfinite(args.mu) or args.mu < 0:
            parser.error("--mu requires --algorithm fedprox and a finite nonnegative value")
        config["fedprox_mu"] = args.mu
    architecture = args.architecture or config.get("architecture", "leaf_cnn")
    if architecture not in ARCHITECTURES:
        raise SystemExit(f"unknown architecture {architecture!r}")
    data_dir = Path(config["output_dir"]) / "data"
    root = Path(config["dataset"])
    data = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    partition = load_partition(data_dir, args.partition)
    config.update(partition=args.partition, dirichlet_alpha=partition.get("alpha"))
    seed_everything(config["seed"], config.get("torch_threads", 2))
    farms = [client["client_id"] for client in partition["clients"]]
    active = [farm for farm in farms if farm != args.dropout]
    if not 1 <= args.quorum <= len(active):
        parser.error("quorum must be between one and the number of invited farms")
    model = build_model(architecture, len(data["classes"]))
    global_state = copy.deepcopy(model.state_dict())
    run_id = uuid.uuid4().hex[:12]
    started_at = datetime.now().astimezone()
    date_marker = f"-{started_at:%Y-%m-%d}-pasada-"
    pass_number = args.pass_number
    if pass_number is None:
        earlier_passes = [path.name.partition(date_marker)[2].split("-", 1)[0]
                          for path in args.output_dir.glob(f"*{date_marker}*.json")]
        pass_number = max((int(value) for value in earlier_passes if value.isdecimal()), default=0) + 1
    run_name = f"{args.algorithm}{date_marker}{pass_number:02d}-{args.partition}-{run_id}"
    status = StatusReporter(args.status_dir / "coordinator.json", role="coordinator",
                            status="starting", phase="starting", run_id=run_id, run_name=run_name,
                            round=0, total_rounds=config["rounds"], quorum=args.quorum,
                            expected_farms=farms, active_farms=active, accepted_farms=[],
                            algorithm=args.algorithm, partition=args.partition,
                            aggregation_rule=args.aggregation_rule, config=config,
                            data_dir=str(data_dir.resolve()), payload_bytes=0,
                            local_epochs=config["local_epochs"],
                            architecture=architecture, event="Preparing RabbitMQ run")
    status.start_heartbeat(2.0)
    print(f"Starting {run_name}", flush=True)
    connection = None
    channel = None
    try:
        status.update(status="connecting", phase="connecting", event="Connecting to RabbitMQ")
        connection = pika.BlockingConnection(params)
        channel = connection.channel()
        channel.exchange_declare(exchange="fl.final.control", exchange_type="direct", durable=True)
        channel.exchange_declare(exchange="fl.final.updates", exchange_type="topic", durable=True)
        channel.exchange_declare(exchange="fl.final.status", exchange_type="topic", durable=True)
        result_queue = f"fl.final.results.{run_id}"
        channel.queue_declare(queue=result_queue, durable=False, exclusive=True, auto_delete=True)
        channel.queue_bind(exchange="fl.final.updates", queue=result_queue, routing_key="fit.*.*")
        channel.queue_bind(exchange="fl.final.status", queue=result_queue, routing_key="worker.status.*")
        for farm in farms:
            command_queue = f"fl.final.command.{farm}"
            channel.queue_declare(queue=command_queue, durable=True)
            channel.queue_bind(exchange="fl.final.control", queue=command_queue, routing_key=farm)
            # Discard commands left by an interrupted earlier coordinator run.
            channel.queue_purge(queue=command_queue)
        channel.confirm_delivery()
        rounds = []
        communication_bytes = 0
        worker_states = {}
        if args.worker_wait_timeout is not None:
            worker_states = wait_for_workers(
                connection, channel, result_queue, status, active, args.quorum,
                args.partition, architecture, args.worker_wait_timeout)
        device = torch.device("cpu")
        validation_path = data_dir / "validation.json"
        validation_rows = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.is_file() else []
        validation_loader = None
        if validation_rows and all((root / row["path"]).is_file() for row in validation_rows):
            validation_loader = loader(root, validation_path, config["image_size"], config["batch_size"])
        for round_number in range(1, config["rounds"] + 1):
            started = time.perf_counter()
            status.update(status="broadcasting", phase="broadcasting", round=round_number,
                          accepted_farms=[], event=f"Sending round {round_number} instructions")
            for farm in active:
                command = {"schema_version": 1, "run_id": run_id, "round": round_number,
                           "model_version": round_number - 1, "farm_id": farm,
                           "architecture": architecture,
                           "algorithm": args.algorithm, "partition": args.partition,
                           "aggregation_rule": args.aggregation_rule,
                           "local_epochs": config["local_epochs"],
                           "learning_rate": config["learning_rate"], "mu": config["fedprox_mu"]}
                body = encode_state(command, global_state)
                communication_bytes += len(body)
                channel.basic_publish(
                    exchange="fl.final.control", routing_key=farm, body=body,
                    properties=pika.BasicProperties(content_type="application/vnd.numpy.npz+json",
                                                    delivery_mode=2,
                                                    message_id=f"{run_id}:{round_number}:fit-ins:{farm}",
                                                    correlation_id=run_id, type="fit_instruction"),
                    mandatory=True)
            status.update(status="collecting_updates", phase="collecting_updates",
                          payload_bytes=communication_bytes,
                          event=f"Waiting for quorum {args.quorum}; received 0/{args.quorum}")
            received = {}
            deadline = time.monotonic() + args.timeout
            while len(received) < args.quorum and time.monotonic() < deadline:
                method, properties, body = channel.basic_get(result_queue, auto_ack=False)
                if method is None:
                    time.sleep(0.05)
                    continue
                try:
                    if method.routing_key.startswith("worker.status."):
                        worker_status = json.loads(body.decode("utf-8"))
                        farm_id = worker_status.get("farm_id")
                        if farm_id in active and method.routing_key == f"worker.status.{farm_id}":
                            previous = worker_states.get(farm_id, {})
                            worker_states[farm_id] = worker_status
                            if worker_status.get("status") == "stopped" and previous.get("status") != "stopped":
                                detail = "update already received" if farm_id in received else "no update received"
                                event = f"{farm_id} stopped in round {round_number}: {detail}."
                                print(event, flush=True)
                                status.update(workers=dict(worker_states), event=event)
                            else:
                                status.update(workers=dict(worker_states))
                        channel.basic_ack(method.delivery_tag)
                        continue
                    metadata, state = decode_state(body)
                    farm = metadata.get("farm_id")
                    reported_epochs = metadata.get("local_epochs", config["local_epochs"])
                    if (metadata.get("schema_version") == 1 and metadata.get("run_id") == run_id
                            and metadata.get("round") == round_number
                            and metadata.get("model_version") == round_number - 1
                            and metadata.get("architecture") == architecture
                            and metadata.get("aggregation_rule") == args.aggregation_rule
                            and farm in active and farm not in received
                            and type(reported_epochs) is int and reported_epochs > 0
                            and metadata.get("sample_count", 0) > 0):
                        received[farm] = (metadata, state)
                        communication_bytes += len(body)
                        status.update(accepted_farms=sorted(received),
                                      payload_bytes=communication_bytes,
                                      event=f"Farm update received ({len(received)}/{args.quorum} quorum)")
                    channel.basic_ack(method.delivery_tag)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    channel.basic_ack(method.delivery_tag)
            if len(received) < args.quorum:
                missing = ", ".join(farm for farm in active if farm not in received)
                raise TimeoutError(f"round {round_number}: quorum {args.quorum} not met; "
                                   f"received {len(received)}; missing updates: {missing}")
            states = [received[farm][1] for farm in sorted(received)]
            counts = [received[farm][0]["sample_count"] for farm in sorted(received)]
            global_state = aggregate_states(states, counts, args.aggregation_rule)
            model.load_state_dict(global_state)
            validation = None
            if validation_loader is not None:
                metrics = evaluate(model, validation_loader, device, len(data["classes"]))
                validation = {key: metrics[key] for key in ("accuracy", "loss", "samples")}
            variant = (f"fedprox_mu_{config['fedprox_mu']:g}"
                       if args.algorithm == "fedprox" else args.algorithm)
            checkpoint_dir = args.output_dir / "checkpoints" / variant / run_id
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"format_version": 1, "architecture": architecture,
                        "round": round_number, "model_state": global_state,
                        "config": {"partition": args.partition, "algorithm": args.algorithm,
                                   "aggregation_rule": args.aggregation_rule}},
                       checkpoint_dir / f"round-{round_number:04d}.ckpt")
            rounds.append({"round": round_number, "participants": sorted(received),
                           "sample_count": sum(counts), "status": "complete" if len(received) == len(farms) else "partial_quorum",
                           "round_seconds": time.perf_counter() - started,
                           "validation": validation,
                           "accepted_client_accuracy": {farm: received[farm][0]["training_accuracy"]
                                                        for farm in sorted(received)
                                                        if type(received[farm][0].get("training_accuracy")) in (float, int)
                                                        and 0 <= received[farm][0]["training_accuracy"] <= 1},
                           "accepted_local_epochs": {farm: received[farm][0].get("local_epochs", config["local_epochs"])
                                                     for farm in sorted(received)},
                           "accepted_client_losses": {farm: received[farm][0]["training_loss"] for farm in received}})
            status.update(status="aggregating", phase="aggregating", accepted_farms=sorted(received),
                          round_metrics=list(rounds),
                          event=f"Aggregated round {round_number}: {len(received)}/{len(farms)} farms")
            print(json.dumps(rounds[-1]), flush=True)
        test_loader = loader(root, data_dir / "test.json", config["image_size"], config["batch_size"])
        test_metrics = evaluate(model, test_loader, device, len(data["classes"]))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        farm_summaries = {}
        for client in partition["clients"]:
            farm = client["client_id"]
            accepted = [row for row in rounds if farm in row["participants"]]
            last = accepted[-1] if accepted else {}
            test_slice = None
            if client.get("test_indices"):
                slice_loader = loader(root, data_dir / "test.json", config["image_size"],
                                      config["batch_size"], client["test_indices"])
                metrics = evaluate(model, slice_loader, device, len(data["classes"]))
                test_slice = {key: metrics[key] for key in ("accuracy", "macro_f1", "loss", "samples")}
            farm_summaries[farm] = {
                "training_samples": len(client["train_indices"]), "accepted_rounds": len(accepted),
                "accepted_local_epochs": sum(row["accepted_local_epochs"][farm] for row in accepted),
                "last_accepted_round": last.get("round"),
                "final_local_training_accuracy": last.get("accepted_client_accuracy", {}).get(farm),
                "final_local_training_loss": last.get("accepted_client_losses", {}).get(farm),
                "global_model_test_slice": test_slice,
            }
        result = {"run_id": run_id, "run_name": run_name, "pass_number": pass_number,
                  "started_at": started_at.isoformat(), "algorithm": args.algorithm,
                  "aggregation_rule": args.aggregation_rule, "architecture": architecture,
                  "partition": args.partition,
                  "data_dir": str(data_dir.resolve()), "config": config,
                  "dropout": args.dropout, "quorum": args.quorum, "timeout_seconds": args.timeout,
                  "worker_wait_timeout_seconds": args.worker_wait_timeout,
                  "rounds": rounds, "global_test": test_metrics, "farm_summaries": farm_summaries,
                  "communication_payload_bytes": communication_bytes,
                  "communication_scope": "serialized fit instructions and accepted fit results; excludes AMQP framing and retransmissions"}
        result_path = args.output_dir / f"{run_name}.json"
        torch.save(global_state, result_path.with_suffix(".pt"))
        write_json_atomic(result_path, result)
        status.update(status="finished", phase="finished", event="Run finished; result and global model saved",
                      result_file=result_path.name,
                      accepted_farms=rounds[-1]["participants"] if rounds else [])
        for farm in active:
            try:
                channel.basic_publish(
                    exchange="fl.final.control", routing_key=farm,
                    body=json.dumps({"run_name": run_name, "farm_summary": farm_summaries[farm]}).encode("utf-8"),
                    properties=pika.BasicProperties(type="run_finished", correlation_id=run_id),
                    mandatory=True)
            except (pika.exceptions.AMQPError, OSError) as exc:
                print(f"Could not notify {farm} that run {run_id} finished: {exc}", flush=True)
        print(f"Completed {run_name} | {len(rounds)}/{config['rounds']} rounds | {result_path.name}", flush=True)
        for farm, summary in farm_summaries.items():
            print(f"[{farm}] FINAL {json.dumps(summary)}", flush=True)
        print(json.dumps({"run_id": run_id, "run_name": run_name, "test_accuracy": test_metrics["accuracy"],
                          "test_macro_f1": test_metrics["macro_f1"],
                          "communication_payload_bytes": communication_bytes}, indent=2))
    except KeyboardInterrupt:
        status.update(status="stopped", phase="stopped", event="Coordinator stopped")
        print("Coordinator stopped.", flush=True)
    except Exception as exc:
        status.update(status="failed", phase="failed", event=str(exc))
        raise
    finally:
        status.stop_heartbeat()
        if channel is not None and channel.is_open:
            channel.close()
        if connection is not None and connection.is_open:
            connection.close()


if __name__ == "__main__":
    main()
