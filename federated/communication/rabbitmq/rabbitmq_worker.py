"""Farm worker for real CNN local training over RabbitMQ."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import pika
import torch

from federated.data_prep.prepare_data import dirichlet_alpha, dirichlet_partition_name, load_partition
from federated.learning.model import ARCHITECTURES, build_model
from federated.monitoring.live_status import StatusReporter
from federated.communication.rabbitmq.rabbitmq_connection import connection_parameters
from federated.learning.run_experiment import evaluate, load_checkpoint, loader, seed_everything, train_local
from federated.communication.serialization import decode_state, encode_state


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm", required=True, choices=("farm-1", "farm-2", "farm-3"))
    partition_args = parser.add_mutually_exclusive_group()
    partition_args.add_argument("--partition", default="dirichlet_alpha_0.5")
    partition_args.add_argument("--dirichlet-alpha", type=dirichlet_alpha,
                                help="select the prepared Dirichlet alpha used by the coordinator")
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES),
                        help="must match the coordinator architecture")
    parser.add_argument("--local-epochs", type=int,
                        help="override the coordinator's epoch count for this farm")
    parser.add_argument("--keep-waiting", action="store_true",
                        help="stay connected after a successful run to accept another run")
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config.json"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="separate local checkpoints from the prepared data/output directory")
    parser.add_argument("--status-dir", type=Path, default=Path("federated/results/live"))
    args = parser.parse_args(argv)
    if args.dirichlet_alpha is not None:
        args.partition = dirichlet_partition_name(args.dirichlet_alpha)
    if args.local_epochs is not None and args.local_epochs < 1:
        parser.error("--local-epochs must be at least one")
    parameters = connection_parameters()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    architecture = args.architecture or config.get("architecture", "leaf_cnn")
    if architecture not in ARCHITECTURES:
        raise SystemExit(f"unknown architecture {architecture!r}")
    data_dir = args.data_dir or Path(config["output_dir"]) / "data"
    checkpoint_root = args.checkpoint_dir or Path(config["output_dir"])
    root = Path(config["dataset"])
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    partition = load_partition(data_dir, args.partition)
    farm_index = int(args.farm.split("-")[1]) - 1
    client = partition["clients"][farm_index]
    status = StatusReporter(args.status_dir / "workers" / f"{args.farm}.json",
                            role="farm", farm_id=args.farm, status="connecting",
                            phase="connecting", partition=args.partition,
                            architecture=architecture, samples=len(client["train_indices"]),
                            local_epochs_override=args.local_epochs,
                            event="Connecting to RabbitMQ")
    status.start_heartbeat(2.0)
    try:
        connection = pika.BlockingConnection(parameters)
        channel = connection.channel()
        channel.exchange_declare(exchange="fl.final.control", exchange_type="direct", durable=True)
        channel.exchange_declare(exchange="fl.final.updates", exchange_type="topic", durable=True)
        queue = f"fl.final.command.{args.farm}"
        channel.queue_declare(queue=queue, durable=True)
        channel.queue_bind(exchange="fl.final.control", queue=queue, routing_key=args.farm)
        channel.basic_qos(prefetch_count=1)
        publisher_connection = pika.BlockingConnection(parameters)
        publisher = publisher_connection.channel()
        publisher.exchange_declare(exchange="fl.final.updates", exchange_type="topic", durable=True)
        publisher.exchange_declare(exchange="fl.final.status", exchange_type="topic", durable=True)
        publisher.confirm_delivery()

        def publish_status() -> None:
            payload = json.dumps(status.snapshot(), separators=(",", ":")).encode("utf-8")
            publisher.basic_publish(
                exchange="fl.final.status", routing_key=f"worker.status.{args.farm}",
                body=payload,
                properties=pika.BasicProperties(content_type="application/json",
                                                correlation_id=status.snapshot().get("run_id")))

        def heartbeat() -> None:
            if not connection.is_open:
                return
            status.flush()
            publish_status()
            connection.call_later(3.0, heartbeat)

        connection.call_later(3.0, heartbeat)
        status.update(status="ready", phase="waiting_for_round", event="Connected to broker; waiting for round command")
        publish_status()
    except Exception as exc:
        status.update(status="failed", phase="failed", event=f"RabbitMQ connection failed: {exc}")
        status.stop_heartbeat()
        raise
    epoch_setting = args.local_epochs if args.local_epochs is not None else "from coordinator"
    print(f"[{args.farm}] READY partition={args.partition} samples={len(client['train_indices'])} local_epochs={epoch_setting}",
          flush=True)
    completed_run = None

    def handle(ch, method, properties, body):
        nonlocal completed_run
        if properties.type == "run_finished":
            finished_run = properties.correlation_id
            ch.basic_ack(method.delivery_tag)
            if not finished_run or finished_run != status.snapshot().get("run_id"):
                return
            if body:
                try:
                    final = json.loads(body)
                    print(f"[{args.farm}] FINAL • {final['run_name']}", flush=True)
                    print(json.dumps(final["farm_summary"], indent=2), flush=True)
                except (ValueError, KeyError, TypeError):
                    print(f"[{args.farm}] run complete ({finished_run})", flush=True)
            if args.keep_waiting:
                status.update(event="Run complete; waiting for a new run")
                publish_status()
                print(f"[{args.farm}] run complete; waiting for a new run", flush=True)
            else:
                completed_run = finished_run
                ch.stop_consuming()
            return

        try:
            metadata, global_state = decode_state(body)
            if metadata.get("schema_version") != 1:
                raise ValueError("unsupported message schema version")
            if metadata.get("farm_id") != args.farm:
                ch.basic_ack(method.delivery_tag)
                return
            if metadata.get("partition") != args.partition:
                raise ValueError("command partition does not match worker partition")
            if metadata.get("architecture") != architecture:
                raise ValueError("command architecture does not match this farm's selected architecture")
            local_epochs = args.local_epochs if args.local_epochs is not None else metadata.get("local_epochs")
            if type(local_epochs) is not int or local_epochs < 1:
                raise ValueError("local epochs must be a positive integer")
            farm_seed = config["seed"] + int(metadata["round"]) * 100 + farm_index
            seed_everything(farm_seed, config.get("torch_threads", 2))
            status.update(status="training", phase="training", run_id=metadata["run_id"],
                          round=metadata["round"], algorithm=metadata["algorithm"],
                          local_epochs=local_epochs,
                          event=f"Training round {metadata['round']} for {local_epochs} local epoch(s)")
            print(f"[{args.farm}] training round={metadata['round']} local_epochs={local_epochs}", flush=True)
            publish_status()
            model = build_model(architecture, len(summary["classes"]))
            model.load_state_dict(global_state, strict=True)
            farm_loader = loader(root, data_dir / "train.json", config["image_size"],
                                 config["batch_size"], client["train_indices"], shuffle=True)
            algorithm = metadata["algorithm"]
            local_optimizer = torch.optim.Adam(model.parameters(), lr=metadata["learning_rate"])
            variant = (f"fedprox_mu_{float(metadata['mu']):g}"
                       if algorithm == "fedprox" else algorithm)
            local_checkpoint = (checkpoint_root / "checkpoints" / "farms"
                                / args.farm / variant / metadata["run_id"])
            previous_checkpoint = local_checkpoint / f"round-{int(metadata['round']) - 1:04d}.ckpt"
            if config.get("resume_local_optimizers", True) and int(metadata["round"]) > 1 and previous_checkpoint.exists():
                prior = load_checkpoint(previous_checkpoint, expected_architecture=architecture)
                if prior.get("farm_id") == args.farm and prior.get("round") == int(metadata["round"]) - 1:
                    if prior.get("optimizer_state"):
                        local_optimizer.load_state_dict(prior["optimizer_state"])
            last_progress_message = [0.0]

            def report_training_progress(completed: int, total: int) -> None:
                now = time.monotonic()
                if now - last_progress_message[0] >= 2.0 or completed == total:
                    last_progress_message[0] = now
                    status.update(status="training", phase="training",
                                  event=f"Training round {metadata['round']}: batch {completed}/{total} "
                                        f"across {local_epochs} local epoch(s)")
                    publish_status()

            local_loss = train_local(
                model, farm_loader, torch.device("cpu"), local_epochs,
                metadata["learning_rate"], global_state if algorithm == "fedprox" else None,
                metadata["mu"] if algorithm == "fedprox" else 0.0,
                optimizer=local_optimizer, progress_callback=report_training_progress)
            local_accuracy = evaluate(model, farm_loader, torch.device("cpu"), len(summary["classes"]))["accuracy"]
            local_checkpoint.mkdir(parents=True, exist_ok=True)
            checkpoint = {"format_version": 1, "architecture": architecture,
                          "round": metadata["round"], "farm_id": args.farm,
                          "model_state": model.state_dict(),
                          "optimizer_state": local_optimizer.state_dict(),
                          "config": {"partition": args.partition, "algorithm": algorithm,
                                     "aggregation_rule": metadata["aggregation_rule"],
                                     "local_epochs": local_epochs}}
            torch.save(checkpoint, local_checkpoint / f"round-{int(metadata['round']):04d}.ckpt")
            torch.save(checkpoint, local_checkpoint / "latest.ckpt")
            response = {"schema_version": 1, "run_id": metadata["run_id"],
                        "round": metadata["round"], "model_version": metadata["model_version"],
                        "architecture": architecture,
                        "aggregation_rule": metadata["aggregation_rule"],
                        "farm_id": args.farm, "sample_count": len(client["train_indices"]),
                        "training_loss": local_loss, "training_accuracy": local_accuracy, "local_epochs": local_epochs}
            payload = encode_state(response, model.state_dict())
            status.update(status="publishing", phase="publishing", event=f"Sending model update for round {metadata['round']}")
            publish_status()
            publisher.basic_publish(
                exchange="fl.final.updates",
                routing_key=f"fit.{metadata['round']}.{args.farm}", body=payload,
                properties=pika.BasicProperties(content_type="application/vnd.numpy.npz+json",
                                                delivery_mode=2,
                                                message_id=f"{metadata['run_id']}:{metadata['round']}:{args.farm}",
                                                correlation_id=metadata["run_id"], type="fit_result"),
                mandatory=True)
            ch.basic_ack(method.delivery_tag)
            print(f"[{args.farm}] sent round={metadata['round']} loss={local_loss:.4f}", flush=True)
            status.update(status="ready", phase="waiting_for_round", last_loss=local_loss,
                          last_completed_round=metadata["round"],
                          event=f"Round {metadata['round']} update accepted by RabbitMQ")
            publish_status()
        except Exception as exc:
            print(f"[{args.farm}] rejected command: {exc}", flush=True)
            status.update(status="ready", phase="waiting_for_round", last_error=str(exc),
                          event=f"Command failed: {exc}")
            publish_status()
            ch.basic_nack(method.delivery_tag, requeue=False)

    try:
        channel.basic_consume(queue=queue, on_message_callback=handle, auto_ack=False)
        channel.start_consuming()
    except KeyboardInterrupt:
        print(f"[{args.farm}] stopped by operator", flush=True)
    finally:
        status.stop_heartbeat()
        if completed_run:
            status.update(status="finished", phase="finished", event="Global model saved; farm client exited")
            print(f"[{args.farm}] run complete ({completed_run}); exiting", flush=True)
        else:
            status.update(status="stopped", phase="stopped", event="Worker stopped")
        try:
            if publisher.is_open:
                publish_status()
        except (pika.exceptions.AMQPError, OSError) as exc:
            print(f"[{args.farm}] could not publish stop status: {exc}", flush=True)
        finally:
            for worker_connection in (connection, publisher_connection):
                if worker_connection.is_open:
                    worker_connection.close()


if __name__ == "__main__":
    main()
