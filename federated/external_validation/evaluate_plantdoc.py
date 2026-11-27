"""Evaluate saved PlantVillage models on the external PlantDoc test split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from federated.learning.model import build_model

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "federated/external_validation/plantdoc_test_data"
DEFAULT_OUT = ROOT / "federated/results/external-validation/plantdoc"
DEFAULT_MODELS = [
    ROOT / f"federated/results/expanded-budget-150-alpha05/centralized-baseline-final/seed-{seed}"
    for seed in (20261108, 20261109, 20261110)
]

# Explicit mapping from the published PlantDoc folder names to this project's 39 PlantVillage labels.
CLASS_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry___healthy",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn___Common_rust",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
}


def image_tensor(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def macro_f1(y_true: list[int], y_pred: list[int], labels: list[int]) -> float:
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 15) -> float:
    result = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [i for i, value in enumerate(confidences)
                   if lower <= value < upper or (index == bins - 1 and value == 1.0)]
        if members:
            accuracy = sum(correct[i] for i in members) / len(members)
            confidence = sum(confidences[i] for i in members) / len(members)
            result += len(members) / len(confidences) * abs(accuracy - confidence)
    return result


def evaluate_model(model_dir: Path, data_root: Path, metadata: dict, batch_size: int) -> dict:
    checkpoint = model_dir / "centralized_model.pt"
    split_summary = json.loads((model_dir / "data/summary.json").read_text(encoding="utf-8"))
    classes = split_summary["classes"]
    class_index = {name: index for index, name in enumerate(classes)}
    expected_classes = sorted(metadata["categories"])
    unknown = set(expected_classes) - CLASS_MAP.keys()
    unmapped_labels = {CLASS_MAP[name] for name in expected_classes} - class_index.keys()
    if unknown or unmapped_labels:
        raise ValueError(f"class mapping incomplete: folders={sorted(unknown)}, labels={sorted(unmapped_labels)}")
    ordered_labels = sorted({CLASS_MAP[name] for name in expected_classes})
    label_ids = [class_index[label] for label in ordered_labels]

    model = build_model("leaf_cnn", len(classes))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    records = metadata["records"]
    true_ids, predicted_ids, confidences, correct = [], [], [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_records = records[start:start + batch_size]
            tensors = torch.stack([image_tensor(data_root / row["local_path"], 48)
                                   for row in batch_records])
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1)
            max_probs, predictions = probs.max(dim=1)
            for offset, row in enumerate(batch_records):
                target = class_index[CLASS_MAP[row["category"]]]
                prediction = int(predictions[offset])
                true_ids.append(target)
                predicted_ids.append(prediction)
                confidence = float(max_probs[offset])
                confidences.append(confidence)
                correct.append(prediction == target)
                loss_sum += float(torch.nn.functional.cross_entropy(
                    logits[offset:offset + 1], torch.tensor([target])).item())

    supports = Counter(true_ids)
    class_rows = []
    for category in expected_classes:
        target = class_index[CLASS_MAP[category]]
        tp = sum(t == target and p == target for t, p in zip(true_ids, predicted_ids))
        fp = sum(t != target and p == target for t, p in zip(true_ids, predicted_ids))
        fn = sum(t == target and p != target for t, p in zip(true_ids, predicted_ids))
        class_rows.append({"plantdoc_category": category, "project_label": CLASS_MAP[category],
                           "support": supports[target], "recall": tp / supports[target] if supports[target] else 0.0,
                           "precision": tp / (tp + fp) if tp + fp else 0.0,
                           "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0})

    counts = Counter()
    for row in metadata["records"]:
        counts[row["category"]] += 1
    predicted_set = set(label_ids)
    metrics = {
        "model": model_dir.name,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "samples": len(true_ids), "mapped_classes": len(expected_classes),
        "accuracy_top1": sum(correct) / len(correct),
        "macro_f1_27_classes": macro_f1(true_ids, predicted_ids, label_ids),
        "macro_recall_27_classes": float(np.mean([row["recall"] for row in class_rows])),
        "top1_prediction_coverage_in_mapped_classes": sum(p in predicted_set for p in predicted_ids) / len(predicted_ids),
        "cross_entropy_39_output_classes": loss_sum / len(true_ids),
        "ece_top1_15_bins": expected_calibration_error(confidences, correct),
        "class_rows": class_rows,
        "class_supports": dict(sorted(counts.items())),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", nargs="*", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    data_root, output = args.data.resolve(), args.output.resolve()
    metadata = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    result_rows = [evaluate_model(path.resolve(), data_root, metadata, args.batch_size)
                   for path in args.models]
    summary_metrics = ("accuracy_top1", "macro_f1_27_classes", "macro_recall_27_classes",
                       "top1_prediction_coverage_in_mapped_classes", "cross_entropy_39_output_classes",
                       "ece_top1_15_bins")
    across_seeds = {
        key: {"n": len(result_rows), "mean": statistics.mean(row[key] for row in result_rows),
              "population_sd": statistics.pstdev(row[key] for row in result_rows)}
        for key in summary_metrics
    }
    payload = {
        "status": "complete", "dataset": "PlantDoc official classification test split",
        "source_repository": metadata["source_repository"], "source_commit": metadata["source_commit"],
        "license": metadata["license"], "image_count": metadata["image_count"],
        "category_count": metadata["category_count"], "dataset_manifest_sha256": hashlib.sha256(
            (data_root / "manifest.json").read_bytes()).hexdigest(),
        "preprocessing": "RGB, resize 48x48 bilinear, float32 [0,1], same as the project inference path",
        "scope_note": "External internet-sourced in-the-wild benchmark; not independently collected farm imagery. Labels are mapped by folder name to 27 of 39 model outputs. No test-time fitting.",
        "models": result_rows, "across_seed_summary": across_seeds,
    }
    (output / "plantdoc-evaluation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "per-class-metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "plantdoc_category", "project_label",
                                                    "support", "recall", "precision", "f1"])
        writer.writeheader()
        for model_result in result_rows:
            for row in model_result["class_rows"]:
                writer.writerow({"model": model_result["model"], **row})
    lines = ["# External PlantDoc evaluation", "",
             f"- Source: {metadata['source_repository']} at commit `{metadata['source_commit']}`.",
             f"- License stated by dataset repository: {metadata['license']}.",
             f"- Official test split: {metadata['image_count']} images in {metadata['category_count']} folders.",
             "- This is an internet-sourced in-the-wild benchmark, not a field collection by this project.",
             "- Metrics use a fixed folder-to-label map, 48x48 RGB bilinear preprocessing, and no fitting on test data.",
             "", "| Model | Top-1 accuracy | Macro-F1 (27 labels) | Macro recall | ECE (15 bins) |",
             "|---|---:|---:|---:|---:|"]
    for result in result_rows:
        lines.append(f"| {result['model']} | {result['accuracy_top1']:.2%} | "
                     f"{result['macro_f1_27_classes']:.4f} | {result['macro_recall_27_classes']:.4f} | "
                     f"{result['ece_top1_15_bins']:.4f} |")
    lines += ["", "Across-seed mean +/- population SD (three checkpoints evaluated on the same fixed external set):", "",
              f"- Top-1 accuracy: {across_seeds['accuracy_top1']['mean']:.2%} +/- {across_seeds['accuracy_top1']['population_sd']:.2%}.",
              f"- Macro-F1 over the 27 mapped classes: {across_seeds['macro_f1_27_classes']['mean']:.4f} +/- {across_seeds['macro_f1_27_classes']['population_sd']:.4f}.",
              f"- Macro recall: {across_seeds['macro_recall_27_classes']['mean']:.4f} +/- {across_seeds['macro_recall_27_classes']['population_sd']:.4f}.",
              f"- ECE with 15 bins: {across_seeds['ece_top1_15_bins']['mean']:.4f} +/- {across_seeds['ece_top1_15_bins']['population_sd']:.4f}."]
    lines += ["", "## Interpretation limits", "",
              "This external test checks cross-dataset transfer from the project's controlled PlantVillage-style training data to internet-sourced natural-background images. Category mapping is based on published test-folder labels. Per-class supports are small and unbalanced; report the CSV and supports with any summary. This is not a substitute for independently sourced Ecuadorian farm images, qualified label review, or a device/network test. Do not use the model for crop treatment decisions.",
              "", "Artifacts: `plantdoc-evaluation.json`, `per-class-metrics.csv`, and the downloaded manifest with per-file hashes.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps([{key: row[key] for key in ("model", "samples", "mapped_classes", "accuracy_top1",
                                                   "macro_f1_27_classes", "macro_recall_27_classes",
                                                   "ece_top1_15_bins")} for row in result_rows], indent=2))


if __name__ == "__main__":
    main()
