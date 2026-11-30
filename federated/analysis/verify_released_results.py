"""Recompute the released LeafCNN and encoder metrics from saved confusion counts."""

import argparse
import hashlib
import json
import math
import statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


RESULTS = Path("federated/results")
MOBILE = RESULTS / "transfer-study-20261129"
DINO = RESULTS / "dinov2-study-20261129"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_metric(observed, expected, description):
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{description}: calculated {observed}, recorded {expected}")


def percent(value):
    return str((Decimal(str(value)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) + "%"


def score(record, expected_samples):
    matrix = record["confusion_matrix"]
    support = [sum(row) for row in matrix]
    predicted = [sum(column) for column in zip(*matrix, strict=True)]
    if sum(support) != expected_samples or record["samples"] != expected_samples:
        raise ValueError("Confusion counts do not match the declared evaluation size")
    true_positive = [row[index] for index, row in enumerate(matrix)]
    accuracy = sum(true_positive) / expected_samples
    macro_f1 = statistics.mean(
        2 * hit / (actual + guess)
        for hit, actual, guess in zip(true_positive, support, predicted, strict=True)
        if actual
    )
    verify_metric(accuracy, record["accuracy"], "Accuracy")
    verify_metric(macro_f1, record["macro_f1"], "Macro-F1")
    return {"accuracy": accuracy, "macro_f1": macro_f1}


def verify_encoders():
    for root in (MOBILE, DINO):
        summary = read_json(root / "summary.json")
        seen = set()
        for key, group in summary["groups"].items():
            if len(group["runs"]) != 3 or seen.intersection(group["runs"]):
                raise ValueError(f"{root.name} {key}: expected three distinct seed runs")
            seen.update(group["runs"])
            for split, sample_count in (("test", 2496), ("external", 236)):
                scores = [
                    score(read_json(root / "runs" / run / "results.json")[split], sample_count)
                    for run in group["runs"]
                ]
                for metric in ("accuracy", "macro_f1"):
                    values = [result[metric] for result in scores]
                    recorded = group[split][metric]
                    verify_metric(statistics.mean(values), recorded["mean"], f"{key} {split} mean {metric}")
                    verify_metric(statistics.pstdev(values), recorded["sd"], f"{key} {split} SD {metric}")
            if key in ("fedavg/dirichlet_alpha_0.5/sample", "fedprox/dirichlet_alpha_0.5/sample"):
                print(f"{root.name} {key}: {percent(group['test']['accuracy']['mean'])} internal, "
                      f"{percent(group['external']['accuracy']['mean'])} PlantDoc")
        if len(seen) != {"transfer-study-20261129": 30, "dinov2-study-20261129": 18}[root.name]:
            raise ValueError(f"Incomplete released matrix: {root.name}")
        print(f"Verified internal and external metrics from {len(seen)} saved runs")


def verify_leafcnn():
    extension = MOBILE / "leafcnn-extension"
    reference = read_json(MOBILE / "reproduction-audit/replay-leafcnn/experiment_results.json")
    for method, baseline in (("pooled", "centralized"), ("fedavg", "fedavg"), ("fedprox", "fedprox_mu_0.01")):
        run = read_json(extension / method / "result.json")
        original = score(reference["models"][baseline]["global_test"], 2496)
        extended = score(run["test"], 2496)
        selected = max(run["history"], key=lambda row: (row["macro_f1"], -row["loss"]))
        if selected != run["best_validation"]:
            raise ValueError(f"{method}: selected checkpoint disagrees with validation history")
        print(f"Full LeafCNN {method}: {percent(original['accuracy'])} -> {percent(extended['accuracy'])}, "
              f"macro-F1 {extended['macro_f1']:.4f}")


def verify_dataset(root):
    fingerprints = read_json(DINO / "training-image-fingerprints.json")
    for split, expected in fingerprints.items():
        rows = read_json(DINO / "data" / f"{split}.json")
        combined = hashlib.sha256()
        for row in rows:
            image = root / row["path"]
            combined.update(hashlib.sha256(image.read_bytes()).hexdigest().encode("ascii"))
        if len(rows) != expected["samples"] or combined.hexdigest() != expected["sha256"]:
            raise ValueError(f"{split} differs from the image snapshot used in the encoder studies")
        print(f"Verified original image bytes for {len(rows)} {split} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Optional root of an authorized original image copy")
    args = parser.parse_args()
    verify_leafcnn()
    verify_encoders()
    if args.dataset:
        verify_dataset(args.dataset)


if __name__ == "__main__":
    main()
