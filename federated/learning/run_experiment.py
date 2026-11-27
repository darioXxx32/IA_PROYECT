"""Run centralized, FedAvg, and FedProx models on the prepared pilot split."""
from __future__ import annotations

import argparse
import copy
import json
import random
import platform
import sys
import time
from collections.abc import Callable
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from federated.data_prep.data import LeafImageDataset
from federated.learning.aggregation import (equal_state_average, hierarchical_average,
                                   weighted_state_average)
from federated.learning.metrics import classification_metrics, round_stability
from federated.learning.model import ARCHITECTURES, build_model


def seed_everything(seed: int, threads: int = 2) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def loader(dataset_root: Path, manifest: Path, image_size: int, batch_size: int,
           indices: list[int] | None = None, shuffle: bool = False) -> DataLoader:
    return DataLoader(LeafImageDataset(dataset_root, manifest, image_size, indices),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device, nclasses: int) -> dict:
    model.eval()
    loss_sum = 0.0
    count = 0
    truths: list[int] = []
    predictions: list[int] = []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, labels).item())
            count += labels.numel()
            truths.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    result = classification_metrics(truths, predictions, nclasses)
    result["loss"] = loss_sum / max(1, count)
    result["samples"] = count
    return result


def train_local(model: nn.Module, data_loader: DataLoader, device: torch.device,
                epochs: int, lr: float, global_state: dict | None = None, mu: float = 0.0,
                optimizer: torch.optim.Optimizer | None = None,
                progress_callback: Callable[[int, int], None] | None = None) -> float:
    model.train()
    optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    reference = ({name: tensor.detach().to(device) for name, tensor in global_state.items()}
                 if global_state is not None else None)
    total_loss = 0.0
    total_seen = 0
    total_steps = max(1, epochs * len(data_loader))
    completed_steps = 0
    for _ in range(epochs):
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if reference is not None and mu > 0:
                proximal = sum((parameter - reference[name]).pow(2).sum()
                               for name, parameter in model.named_parameters())
                loss = loss + (mu / 2.0) * proximal
            loss.backward()
            optimizer.step()
            completed_steps += 1
            if progress_callback is not None:
                progress_callback(completed_steps, total_steps)
            total_loss += float(loss.detach().item()) * labels.numel()
            total_seen += labels.numel()
    return total_loss / max(1, total_seen)


def aggregate_states(states: list[dict], sample_counts: list[int],
                     rule: str = "sample_weighted") -> dict:
    if rule == "sample_weighted":
        return weighted_state_average(states, sample_counts)
    if rule == "equal_client":
        if len(states) != len(sample_counts):
            raise ValueError("states and sample counts must be aligned")
        if any(not isinstance(count, int) or isinstance(count, bool) or count <= 0
               for count in sample_counts):
            raise ValueError("sample counts must be positive integers")
        return equal_state_average(states)
    raise ValueError(f"unknown aggregation rule {rule!r}")


def save_checkpoint(path: Path, *, model: nn.Module, architecture: str,
                    round_number: int, run_config: dict, optimizer_state: dict | None = None,
                    farm_id: str | None = None) -> None:
    """Persist model weights and enough metadata to identify the training state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "architecture": architecture,
                "round": round_number, "farm_id": farm_id,
                "model_state": model.state_dict(), "optimizer_state": optimizer_state,
                "config": run_config}, path)


def load_checkpoint(path: Path, *, expected_architecture: str | None = None,
                    map_location: str | torch.device = "cpu") -> dict:
    """Load a project checkpoint and verify its architecture before restoring it."""
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    if expected_architecture and checkpoint["architecture"] != expected_architecture:
        raise ValueError(f"checkpoint architecture {checkpoint['architecture']} does not match {expected_architecture}")
    return checkpoint


def run_federated(name: str, config: dict, root: Path, data_dir: Path,
                  output_dir: Path, device: torch.device, classes: list[str],
                  partition: dict, validation_loader: DataLoader,
                  initial_state: dict, result_name: str | None = None,
                  aggregation_rule: str = "sample_weighted") -> dict:
    effective_rule = ("hierarchical_sample_weighted" if name == "hierarchical"
                      else aggregation_rule)
    config = dict(config, aggregation_rule=effective_rule)
    architecture = config["architecture"]
    checkpoint_variant = result_name or name
    model = build_model(architecture, len(classes)).to(device)
    model.load_state_dict(initial_state)
    round_rows = []
    total_payload_bytes = 0
    for round_number in range(1, config["rounds"] + 1):
        global_state = copy.deepcopy(model.state_dict())
        client_states = []
        sample_counts = []
        client_losses = []
        for client in partition["clients"]:
            client_id = client["client_id"]
            train_manifest = data_dir / "train.json"
            farm_loader = loader(root, train_manifest, config["image_size"], config["batch_size"],
                                 client["train_indices"], shuffle=True)
            local_model = build_model(architecture, len(classes)).to(device)
            local_model.load_state_dict(global_state)
            mu = config["fedprox_mu"] if name == "fedprox" else 0.0
            local_optimizer = torch.optim.Adam(local_model.parameters(), lr=config["learning_rate"])
            run_id = config["run_id"]
            farm_checkpoint_dir = output_dir / "checkpoints" / "farms" / client_id / checkpoint_variant / run_id
            farm_checkpoint_dir.mkdir(parents=True, exist_ok=True)
            optimizer_state = None
            resume_path = farm_checkpoint_dir / "latest.ckpt"
            if config.get("resume_local_optimizers", True) and resume_path.exists():
                saved = load_checkpoint(resume_path, expected_architecture=architecture, map_location=device)
                if saved.get("round") != round_number - 1:
                    raise ValueError(f"checkpoint round mismatch at {resume_path}; expected {round_number - 1}")
                if saved.get("farm_id") != client_id or saved["config"].get("partition") != config.get("partition"):
                    raise ValueError(f"checkpoint at {resume_path} belongs to another farm/partition")
                optimizer_state = saved.get("optimizer_state")
                if optimizer_state:
                    local_optimizer.load_state_dict(optimizer_state)
            local_loss = train_local(local_model, farm_loader, device,
                                     config["local_epochs"], config["learning_rate"],
                                     global_state if name == "fedprox" else None, mu,
                                     optimizer=local_optimizer)
            optimizer_state = local_optimizer.state_dict()
            checkpoint = {"format_version": 1, "architecture": architecture,
                          "round": round_number, "farm_id": client_id,
                          "model_state": local_model.state_dict(),
                          "optimizer_state": optimizer_state, "config": config}
            torch.save(checkpoint, farm_checkpoint_dir / f"round-{round_number:04d}.ckpt")
            torch.save(checkpoint, resume_path)
            client_states.append({key: value.detach().cpu().clone()
                                  for key, value in local_model.state_dict().items()})
            sample_counts.append(len(client["train_indices"]))
            client_losses.append({"client_id": client_id, "loss": local_loss,
                                  "samples": len(client["train_indices"])})
        if name == "hierarchical":
            regions = config.get("regions", {"north": ["farm-1", "farm-2"],
                                               "south": ["farm-3"]})
            states_by_farm = {client["client_id"]: state
                              for client, state in zip(partition["clients"], client_states)}
            samples_by_farm = {client["client_id"]: count
                               for client, count in zip(partition["clients"], sample_counts)}
            aggregated, regional_details = hierarchical_average(states_by_farm, samples_by_farm, regions)
        else:
            aggregated = aggregate_states(client_states, sample_counts, aggregation_rule)
            regional_details = None
        model.load_state_dict(aggregated)
        valid = evaluate(model, validation_loader, device, len(classes))
        model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
        total_payload_bytes += 2 * model_bytes * len(partition["clients"])
        round_row = {"round": round_number, "validation": valid,
                           "client_training": client_losses,
                           "estimated_payload_bytes": 2 * model_bytes * len(partition["clients"])}
        if regional_details is not None:
            round_row["regional_aggregation"] = regional_details
        round_rows.append(round_row)
        checkpoint_dir = output_dir / "checkpoints" / "global" / checkpoint_variant / config["run_id"]
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(checkpoint_dir / f"round-{round_number:04d}.ckpt",
                        model=model, architecture=architecture, round_number=round_number,
                        run_config=config)
    test_loader = loader(root, data_dir / "test.json", config["image_size"], config["batch_size"])
    global_test = evaluate(model, test_loader, device, len(classes))
    farm_tests = {}
    for client in partition["clients"]:
        farm_tests[client["client_id"]] = evaluate(
            model, loader(root, data_dir / "test.json", config["image_size"],
                          config["batch_size"], client["test_indices"]), device, len(classes))
    result = {"algorithm": name, "aggregation_rule": effective_rule,
              "rounds": round_rows,
              "global_test": global_test, "per_farm_test": farm_tests,
              "estimated_total_parameter_payload_bytes": total_payload_bytes}
    stem = result_name or name
    (output_dir / f"{stem}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), output_dir / f"{stem}_model.pt")
    save_checkpoint(output_dir / "checkpoints" / "global" / checkpoint_variant / config["run_id"] / "final.ckpt", model=model,
                    architecture=architecture, round_number=config["rounds"], run_config=config)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config.json"))
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES),
                        help="override architecture; all participating FL farms must match")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.architecture:
        config["architecture"] = args.architecture
    architecture = config.setdefault("architecture", "leaf_cnn")
    if architecture not in ARCHITECTURES:
        raise SystemExit(f"unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}")
    farm_architectures = config.get("farm_architectures", {})
    if any(value != architecture for value in farm_architectures.values()):
        raise SystemExit("FedAvg/FedProx requires the same compatible architecture on all participating farms")
    config["run_id"] = config.get("run_id") or uuid.uuid4().hex[:12]
    seed_everything(config["seed"], config.get("torch_threads", 2))
    root = Path(config["dataset"])
    output_dir = Path(config["output_dir"])
    data_dir = output_dir / "data"
    if not (data_dir / "summary.json").is_file():
        raise SystemExit("Prepared manifests not found; run python -m federated.data_prep.prepare_data first")
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    expected_split_seed = config.get("split_seed", config["seed"])
    expected_partition_seed = config.get("partition_seed", config["seed"])
    if summary.get("split_seed", summary.get("seed")) != expected_split_seed:
        raise SystemExit("prepared split seed differs from config; regenerate manifests with prepare_data")
    if summary.get("partition_seed", summary.get("seed")) != expected_partition_seed:
        raise SystemExit("prepared partition seed differs from config; regenerate manifests with prepare_data")
    classes = summary["classes"]
    device = torch.device(config["device"] if config["device"] == "cpu" or torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_loader = loader(root, data_dir / "validation.json", config["image_size"], config["batch_size"])
    train_loader = loader(root, data_dir / "train.json", config["image_size"], config["batch_size"], shuffle=True)
    initial_model = build_model(architecture, len(classes))
    initial_state = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
    results = {"run_id": config["run_id"], "config": config, "architecture": architecture,
               "farm_architectures": farm_architectures,
               "class_count": len(classes), "device": str(device),
               "environment": {"python": sys.version, "platform": platform.platform(),
                              "torch": torch.__version__, "numpy": np.__version__},
               "models": {}}
    start = time.perf_counter()
    if "centralized" in config["models"]:
        seed_everything(config["seed"], config.get("torch_threads", 2))
        model = build_model(architecture, len(classes)).to(device)
        model.load_state_dict(initial_state)
        loss = train_local(model, train_loader, device,
                           config["rounds"] * config["local_epochs"], config["learning_rate"])
        validation = evaluate(model, validation_loader, device, len(classes))
        test = evaluate(model, loader(root, data_dir / "test.json", config["image_size"], config["batch_size"]),
                        device, len(classes))
        results["models"]["centralized"] = {"training_loss": loss, "validation": validation, "global_test": test}
        torch.save(model.state_dict(), output_dir / "centralized_model.pt")
        save_checkpoint(output_dir / "checkpoints" / "global" / "centralized" / config["run_id"] / "final.ckpt", model=model,
                        architecture=architecture, round_number=config["rounds"], run_config=config)
    partition_name = config.get("partition", "dirichlet_alpha_0.5")
    partition = json.loads((data_dir / f"partition-{partition_name}.json").read_text(encoding="utf-8"))
    if "fedavg" in config["models"]:
        seed_everything(config["seed"], config.get("torch_threads", 2))
        initial_model = build_model(architecture, len(classes))
        initial_state = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
        results["models"]["fedavg"] = run_federated(
            "fedavg", config, root, data_dir, output_dir, device, classes,
            partition, validation_loader, initial_state)
    if "fedavg_equal" in config["models"]:
        seed_everything(config["seed"], config.get("torch_threads", 2))
        initial_model = build_model(architecture, len(classes))
        initial_state = {key: value.detach().cpu().clone()
                         for key, value in initial_model.state_dict().items()}
        results["models"]["fedavg_equal"] = run_federated(
            "fedavg", config, root, data_dir, output_dir, device, classes,
            partition, validation_loader, initial_state,
            result_name="fedavg_equal", aggregation_rule="equal_client")
    if "hierarchical" in config["models"]:
        seed_everything(config["seed"], config.get("torch_threads", 2))
        initial_model = build_model(architecture, len(classes))
        initial_state = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
        results["models"]["hierarchical"] = run_federated(
            "hierarchical", config, root, data_dir, output_dir, device, classes,
            partition, validation_loader, initial_state)
    if "fedprox" in config["models"]:
        mu_values = config.get("fedprox_mu_values", [config["fedprox_mu"]])
        for mu in mu_values:
            seed_everything(config["seed"], config.get("torch_threads", 2))
            initial_model = build_model(architecture, len(classes))
            initial_state = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
            variant_config = dict(config, fedprox_mu=mu)
            key = f"fedprox_mu_{mu:g}"
            results["models"][key] = run_federated(
                "fedprox", variant_config, root, data_dir, output_dir, device, classes,
                partition, validation_loader, initial_state, result_name=key)
    results["elapsed_seconds"] = time.perf_counter() - start
    results["stability_s_delta_accuracy"] = {}
    for algorithm, model_result in results["models"].items():
        if "rounds" in model_result:
            accuracies = [row["validation"]["accuracy"] for row in model_result["rounds"]]
            results["stability_s_delta_accuracy"][algorithm] = round_stability(accuracies)
    (output_dir / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"device": str(device), "class_count": len(classes),
                      "split_counts": summary["split_counts"],
                      "models": {name: {"accuracy": value.get("global_test", {}).get("accuracy"),
                                        "macro_f1": value.get("global_test", {}).get("macro_f1")}
                                 for name, value in results["models"].items()},
                      "elapsed_seconds": results["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
