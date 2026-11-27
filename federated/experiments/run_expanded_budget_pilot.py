"""Run one paired 150-train-images/class pilot and pooled baseline.

The pilot is deliberately stored separately from completed multi-seed matrices.
It shares one duplicate-safe split/holdout across centralized, FedAvg, and
FedProx, and must not be reported as a replicated result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from federated.analysis.centralized_comparison import normalize_centralized_config


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")


def run_logged(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path,
                        default=Path("federated/results/repeated-seed-100train/base-config.json"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("federated/results/expanded-budget-pilot-150train"))
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--split-seed", type=int, default=20261107)
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    args = parser.parse_args()
    base_path = args.base_config if args.base_config.is_absolute() else ROOT / args.base_config
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    base = load(base_path)

    config = dict(base)
    config.update({
        "seed": args.seed,
        "split_seed": args.split_seed,
        "partition_seed": args.seed,
        "partition": args.partition,
        "max_train_per_class": 150,
        "max_validation_per_class": 20,
        "max_test_per_class": 20,
        "rounds": 20,
        "local_epochs": 1,
        "models": ["fedavg", "fedprox"],
        "fedprox_mu_values": [0.01],
        "output_dir": str((output_root / "federated").relative_to(ROOT)
                          if (output_root / "federated").is_relative_to(ROOT)
                          else (output_root / "federated").resolve()),
        "run_id": f"expanded-150-{args.partition}-seed-{args.seed}",
    })
    output_root.mkdir(parents=True, exist_ok=True)
    config_path = output_root / "federated-config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    plan = {
        "status": "running",
        "scope": "single-seed pilot; not a completed matrix",
        "seed": args.seed,
        "split_seed": args.split_seed,
        "partition": args.partition,
        "images_per_class": {"train": 150, "validation": 20, "test": 20},
        "classes": 39,
        "rounds": 20,
        "methods": ["Centralized", "FedAvg", "FedProx (mu=0.01)"],
        "holdout_policy": "same duplicate-safe validation/test manifests for all methods",
    }
    (output_root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    print("Preparing duplicate-safe 150/20/20 manifests", flush=True)
    run_logged([sys.executable, "-u", "-m", "federated.data_prep.prepare_data", "--config", str(config_path)],
               output_root / "logs" / "prepare.log")
    data_dir = ROOT / config["output_dir"] / "data"
    split_summary = load(data_dir / "summary.json")
    if len(split_summary.get("classes", [])) != 39:
        raise ValueError("Expected 39 classes in the prepared split")
    split_counts = split_summary["split_counts"]
    if split_counts != {"train": 5850, "validation": 780, "test": 780}:
        raise ValueError(f"Prepared split counts differ from the declared 150/20/20 cap: {split_counts}")
    hashes = {split: hashlib.sha256((data_dir / f"{split}.json").read_bytes()).hexdigest()
              for split in SPLITS}
    (output_root / "manifest-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n",
                                                       encoding="utf-8")

    print("Training the paired FedAvg/FedProx pilot", flush=True)
    run_logged([sys.executable, "-u", "-m", "federated.learning.run_experiment", "--config", str(config_path)],
               output_root / "logs" / "federated.log")
    federated_result = load(ROOT / config["output_dir"] / "experiment_results.json")

    central_dir = output_root / "centralized"
    central_config = normalize_centralized_config(config, central_dir, f"centralized-150-{args.seed}")
    central_config_path = output_root / "centralized-config.json"
    central_config_path.write_text(json.dumps(central_config, indent=2) + "\n", encoding="utf-8")
    central_data_dir = central_dir / "data"
    central_data_dir.mkdir(parents=True, exist_ok=True)
    for split in (*SPLITS, "summary", "partition-iid"):
        source = data_dir / f"{split}.json"
        target = central_data_dir / f"{split}.json"
        target.write_bytes(source.read_bytes())
    central_hashes = {split: hashlib.sha256((central_data_dir / f"{split}.json").read_bytes()).hexdigest()
                      for split in SPLITS}
    if central_hashes != hashes:
        raise ValueError("Pooled baseline manifests do not match the federated pilot")
    print("Training the pooled baseline on the same data and holdout", flush=True)
    run_logged([sys.executable, "-u", "-m", "federated.learning.run_experiment", "--config", str(central_config_path)],
               output_root / "logs" / "centralized.log")
    centralized_result = load(central_dir / "experiment_results.json")

    result = {
        "experiment_type": "expanded_budget_single_seed_pilot",
        "run_id": config["run_id"],
        "architecture": config["architecture"],
        "config": config,
        **plan,
        "status": "complete",
        "split_counts": split_counts,
        "manifest_sha256": hashes,
        "federated": federated_result,
        "centralized": centralized_result,
    }
    (output_root / "pilot-results.json").write_text(json.dumps(result, indent=2) + "\n",
                                                     encoding="utf-8")
    (output_root / "expanded-budget-pilot-150train.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = [("Centralized", centralized_result["models"]["centralized"]["global_test"])]
    rows.extend((name, metrics["global_test"]) for name, metrics in federated_result["models"].items())
    lines = ["# Expanded-budget 150-image pilot", "",
             "This is a single-seed pilot, not a replicated comparison or a field-quality claim.",
             f"- Seed: {args.seed}; fixed split seed: {args.split_seed}; partition: {args.partition}.",
             f"- Data: {split_counts['train']} training, {split_counts['validation']} validation, and {split_counts['test']} test images across 39 classes.",
             "- Centralized, FedAvg, and FedProx use identical duplicate-safe split manifests.",
             "- Federated budget: 20 rounds, one local epoch per farm per round; FedProx mu=0.01.",
             "- Results are exploratory until repeated across seeds and partition regimes.", "",
             "| Method | Test accuracy | Macro-F1 | Test samples |", "|---|---:|---:|---:|"]
    for name, metrics in rows:
        lines.append(f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | {metrics['samples']} |")
    (output_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Pilot complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
