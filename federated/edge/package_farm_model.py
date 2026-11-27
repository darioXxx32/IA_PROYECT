"""Package one declared centralized checkpoint with validation-only temperature scaling."""
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from federated.data_prep.data import LeafImageDataset
from federated.learning.model import build_model


ROOT = Path(__file__).resolve().parents[2]


def expected_calibration_error(probabilities: torch.Tensor, labels: torch.Tensor,
                               bins: int = 15) -> float:
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(labels)
    error = torch.zeros((), dtype=torch.float64)
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        mask = (confidence > lower) & (confidence <= upper if index == bins - 1
                                       else confidence <= upper)
        if mask.any():
            error += mask.double().mean() * (confidence[mask].double().mean()
                                             - correct[mask].double().mean()).abs()
    return float(error.item())


def collect_validation_logits(model: torch.nn.Module, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    logits, labels = [], []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            logits.append(model(images).cpu())
            labels.append(targets.cpu())
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    log_temperature = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0).item())


def package_model(result_dir: Path, output_dir: Path) -> dict:
    result = json.loads((result_dir / "centralized_result.json").read_text(encoding="utf-8"))
    config = result["config"]
    model_result = result["models"]["centralized"]
    data_dir = result_dir / "data"
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    classes = summary["classes"]
    if len(classes) != result["class_count"]:
        raise ValueError("class manifest does not match the trained model output dimension")
    model = build_model(result["architecture"], len(classes))
    state = torch.load(result_dir / "centralized_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    dataset_root = Path(config["dataset"])
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    validation = DataLoader(LeafImageDataset(dataset_root, data_dir / "validation.json",
                                            config["image_size"]),
                            batch_size=config["batch_size"], shuffle=False)
    logits, labels = collect_validation_logits(model, validation)
    temperature = fit_temperature(logits, labels)
    uncalibrated = torch.softmax(logits, dim=1)
    calibrated = torch.softmax(logits / temperature, dim=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "model.pt"
    shutil.copy2(result_dir / "centralized_model.pt", weights_path)
    metadata = {
        "schema_version": 1,
        "model_version": f"leaf-cnn-central-seed-{config['seed']}",
        "architecture": result["architecture"], "class_names": classes,
        "image_size": int(config["image_size"]), "temperature": temperature,
        "preprocessing": "RGB, bilinear resize, float32 [0,1], CHW",
        "model_sha256": __import__("hashlib").sha256(weights_path.read_bytes()).hexdigest(),
        "training": {"seed": config["seed"], "split_seed": config["split_seed"],
                     "epochs": int(config["rounds"]) * int(config["local_epochs"]),
                     "max_train_per_class": config.get("max_train_per_class"),
                     "optimizer": config["optimizer"], "learning_rate": config["learning_rate"]},
        "validation_calibration": {"samples": int(labels.numel()),
            "ece_before": expected_calibration_error(uncalibrated, labels),
            "ece_after": expected_calibration_error(calibrated, labels),
            "nll_before": float(F.cross_entropy(logits, labels).item()),
            "nll_after": float(F.cross_entropy(logits / temperature, labels).item()),
            "temperature_fitted_on": "validation split only", "ece_bins": 15},
        "held_out_test": {"samples": model_result["global_test"]["samples"],
            "accuracy": model_result["global_test"]["accuracy"],
            "macro_f1": model_result["global_test"]["macro_f1"]},
        "status": "research_demo_only_not_validated_for_field_diagnosis",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path,
                        default=Path("federated/results/repeated-seed/centralized-baseline/seed-20261108"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/repeated-seed/centralized-baseline/farm-app-package"))
    args = parser.parse_args()
    result_dir = args.result_dir if args.result_dir.is_absolute() else ROOT / args.result_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    metadata = package_model(result_dir, output_dir)
    print(json.dumps({"package": str(output_dir), "model_version": metadata["model_version"],
                      "test_accuracy": metadata["held_out_test"]["accuracy"],
                      "test_macro_f1": metadata["held_out_test"]["macro_f1"],
                      "validation_ece_before": metadata["validation_calibration"]["ece_before"],
                      "validation_ece_after": metadata["validation_calibration"]["ece_after"],
                      "temperature": metadata["temperature"]}, indent=2))


if __name__ == "__main__":
    main()
