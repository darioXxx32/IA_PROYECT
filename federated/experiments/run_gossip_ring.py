"""Run a synchronous three-farm CNN ring-gossip simulation on one machine."""
from __future__ import annotations

import argparse
import csv
import json
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from federated.experiments.dropout_evidence import artifact_reference
from federated.experiments.gossip_ring import (
    clone_cpu_state,
    edge_rms_disagreement,
    mix_ring_states,
    state_payload_bytes,
)
from federated.learning.model import build_model
from federated.learning.run_experiment import evaluate, loader, seed_everything, train_local
from federated.learning.run_experiment import save_checkpoint


ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True,
                        help="a matched architecture-run config whose output_dir contains prepared/data")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/gossip-ring-20261122"))
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    args = parser.parse_args()
    config_path = _resolve(args.config)
    config_document = json.loads(config_path.read_text(encoding="utf-8"))
    config = config_document.get("config", config_document)
    rounds = args.rounds if args.rounds is not None else int(config["rounds"])
    local_epochs = args.local_epochs if args.local_epochs is not None else int(config["local_epochs"])
    if rounds < 1 or local_epochs < 1:
        parser.error("rounds and local epochs must be positive")

    prepared_root = _resolve(config["output_dir"])
    data_dir = prepared_root / "data"
    dataset_root = _resolve(config["dataset"])
    metadata = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    partition_name = config.get("partition", "iid")
    partition = json.loads((data_dir / f"partition-{partition_name}.json").read_text(encoding="utf-8"))
    clients = partition["clients"]
    if len(clients) < 2:
        parser.error("ring gossip requires at least two farm clients")
    if len({row["client_id"] for row in clients}) != len(clients):
        parser.error("farm IDs in the partition must be unique")

    run_config = dict(config)
    run_config.pop("worker_urls", None)
    run_config.pop("transport", None)
    run_config.update({"run_id": f"gossip-{uuid.uuid4().hex[:10]}",
                       "rounds": rounds, "local_epochs": local_epochs,
                       "topology": "directed_synchronous_ring",
                       "mixing_rule": "0.5 local + 0.5 predecessor",
                       "execution_scope": "in_process_simulation_no_network"})
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps({
        "source_config": str(config_path), "config": run_config,
        "partition_file": str(data_dir / f"partition-{partition_name}.json"),
        "data_summary": str(data_dir / "summary.json")}, indent=2), encoding="utf-8")

    seed = int(config.get("seed", 20261118))
    seed_everything(seed, int(config.get("torch_threads", 2)))
    device = torch.device("cpu")
    model_name = config.get("architecture", "leaf_cnn")
    models = [build_model(model_name, len(classes)).to(device) for _ in clients]
    initial_state = clone_cpu_state(models[0])
    for model in models:
        model.load_state_dict(initial_state)
    optimizers = [torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
                  for model in models]
    farm_loaders = [loader(dataset_root, data_dir / "train.json", int(config["image_size"]),
                           int(config["batch_size"]), client["train_indices"], shuffle=True)
                    for client in clients]
    validation_loader = loader(dataset_root, data_dir / "validation.json",
                               int(config["image_size"]), int(config["batch_size"]))
    test_loader = loader(dataset_root, data_dir / "test.json",
                         int(config["image_size"]), int(config["batch_size"]))

    start = time.perf_counter()
    messages: list[dict] = []
    round_rows: list[dict] = []
    for round_number in range(1, rounds + 1):
        local_losses = []
        local_states = []
        for model, optimizer, farm_loader, client in zip(models, optimizers, farm_loaders, clients):
            local_loss = train_local(model, farm_loader, device, local_epochs,
                                     float(config["learning_rate"]), optimizer=optimizer)
            local_losses.append({"farm_id": client["client_id"], "loss": local_loss,
                                 "samples": len(client["train_indices"])})
            local_states.append(clone_cpu_state(model))

        payload_bytes = state_payload_bytes(local_states[0])
        for sender, client in enumerate(clients):
            receiver = (sender + 1) % len(clients)
            messages.append({"round": round_number,
                             "version": round_number,
                             "sender": client["client_id"],
                             "receiver": clients[receiver]["client_id"],
                             "payload_bytes_estimate": payload_bytes,
                             "transport": "in_memory_simulation"})
        mixed_states = mix_ring_states(local_states)
        for model, state in zip(models, mixed_states):
            model.load_state_dict(state)

        val_metrics = [evaluate(model, validation_loader, device, len(classes))
                       for model in models]
        row = {
            "round": round_number,
            "version": round_number,
            "local_training": local_losses,
            "validation_by_farm": {client["client_id"]: metric
                                   for client, metric in zip(clients, val_metrics)},
            "mean_validation_accuracy": float(np.mean([m["accuracy"] for m in val_metrics])),
            "mean_validation_macro_f1": float(np.mean([m["macro_f1"] for m in val_metrics])),
            "edge_rms_disagreement_after_gossip": edge_rms_disagreement(mixed_states),
            "directed_messages": len(clients),
            "estimated_model_payload_bytes": payload_bytes * len(clients),
            "committed": True,
        }
        round_rows.append(row)
        for client, model in zip(clients, models):
            save_checkpoint(output_dir / "checkpoints" / client["client_id"]
                            / f"round-{round_number:04d}.ckpt",
                            model=model, architecture=model_name, round_number=round_number,
                            run_config=run_config, optimizer_state=None,
                            farm_id=client["client_id"])
        print(f"round {round_number}/{rounds}: mean val acc="
              f"{row['mean_validation_accuracy']:.4f}; edge RMS="
              f"{row['edge_rms_disagreement_after_gossip']:.6g}", flush=True)

    elapsed = time.perf_counter() - start
    final_by_farm = {client["client_id"]: evaluate(model, test_loader, device, len(classes))
                     for client, model in zip(clients, models)}
    result = {
        "experiment_type": "peer_gossip_ring_simulation",
        "run_id": run_config["run_id"],
        "status": "complete",
        "scope": "in-process simulation; no sockets, broker, or physical distributed nodes",
        "topology": {"type": "directed_ring", "successor": {
            client["client_id"]: clients[(index + 1) % len(clients)]["client_id"]
            for index, client in enumerate(clients)},
            "mixing_rule": "new_i = 0.5 * local_i + 0.5 * received_from_predecessor"},
        "config": run_config,
        "farm_metadata": [{"farm_id": client["client_id"],
                           "train_samples": len(client["train_indices"]),
                           "represented_classes": len(client.get("class_counts", {})),
                           "class_counts": client.get("class_counts", {}),
                           "test_samples": len(client.get("test_indices", []))}
                          for client in clients],
        "global_class_counts": dict(Counter(
            name for client in clients for name, count in client.get("class_counts", {}).items()
            for _ in range(count))),
        "split_counts": metadata.get("split_counts", {}),
        "partition_file": str(data_dir / f"partition-{partition_name}.json"),
        "rounds": round_rows,
        "final_test_by_farm": final_by_farm,
        "mean_final_test_accuracy": float(np.mean([m["accuracy"] for m in final_by_farm.values()])),
        "mean_final_test_macro_f1": float(np.mean([m["macro_f1"] for m in final_by_farm.values()])),
        "final_edge_rms_disagreement": edge_rms_disagreement(
            [clone_cpu_state(model) for model in models]),
        "message_count": len(messages),
        "estimated_parameter_payload_bytes": sum(m["payload_bytes_estimate"] for m in messages),
        "payload_note": "Raw tensor sizes only; excludes HTTP/AMQP headers and network framing.",
        "elapsed_seconds_single_run": elapsed,
        "failure_model": "all farms participate synchronously; dropouts and stale messages are not simulated",
        "checkpoint_files": [
            artifact_reference(output_dir / "checkpoints" / client["client_id"]
                               / f"round-{rounds:04d}.ckpt", ROOT)
            for client in clients
        ],
    }
    result_path = output_dir / "gossip-ring-results.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output_dir / "messages.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(messages[0]))
        writer.writeheader()
        writer.writerows(messages)
    report = f"""# Peer-to-peer ring gossip simulation\n\n- Status: complete, one run; **simulation only** (all farms executed in one Python process).\n- Topology: directed ring with `{len(clients)}` farms; each farm sends its local model state to its successor.\n- Round rule: each farm averages its own locally trained weights with the state received from its predecessor (0.5/0.5). The mixing matrix is doubly stochastic for the synchronous ring.\n- Matched source partition: `{partition_name}`, seed `{seed}`, {rounds} rounds, {local_epochs} local epoch(s), shared validation/test manifests.\n- Final mean node test accuracy: {result['mean_final_test_accuracy']:.4f}; macro-F1: {result['mean_final_test_macro_f1']:.4f}.\n- Messages: {result['message_count']} directed state transfers; estimated raw tensor payload {result['estimated_parameter_payload_bytes']:,} bytes.\n- Final edge RMS parameter disagreement: {result['final_edge_rms_disagreement']:.8g}.\n- Runtime: {elapsed:.2f} s for this single local run; not a network benchmark.\n\n## Interpretation limits\n\nThis prototype demonstrates neighbor-only synchronous model mixing without a central aggregator in the update loop. It is not a networked peer-to-peer service: messages are passed in memory, every farm is assumed available, and stale versions, node churn, timeouts, and recovery are not tested. The final per-farm test evaluations are read by the local experiment runner after training; that post-hoc evaluation does not participate in aggregation. One run is a protocol demonstration, not comparative evidence that ring gossip improves model quality.\n\n## Files\n\n- `gossip-ring-results.json`: configuration, per-round metrics, and endpoint measurements.\n- `messages.csv`: directed sender/receiver/version records and estimated payload.\n- `checkpoints/`: each farm's local model state after every gossip round.\n"""
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"saved {result_path}", flush=True)


if __name__ == "__main__":
    main()
