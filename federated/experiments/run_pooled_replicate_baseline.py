"""Add pooled CNN baselines to the completed repeated-seed FedAvg/FedProx matrix."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from federated.analysis.centralized_comparison import (
    assert_manifests_match, build_repeated_training_rows, normalize_centralized_config,
    summarize_metric,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_NAME = "centralized-baseline"
FIELDS = ["seed", "partition", "test_samples", "central_accuracy", "central_macro_f1",
          "fedavg_accuracy", "fedavg_macro_f1", "fedprox_accuracy", "fedprox_macro_f1",
          "central_minus_fedavg_accuracy", "central_minus_fedprox_accuracy",
          "fedprox_minus_fedavg_accuracy", "central_minus_fedavg_macro_f1",
          "central_minus_fedprox_macro_f1", "fedprox_minus_fedavg_macro_f1"]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"training failed ({result.returncode}); inspect {log_path}")


def run_baselines(matrix_root: Path, output_root: Path) -> dict[int, dict]:
    source = read_json(matrix_root / "replicate-summary.json")
    plan = source.get("plan", {})
    if source.get("missing") or source.get("completed_replicates") != source.get("expected_replicates"):
        raise ValueError("repeated-seed FedAvg/FedProx matrix is incomplete")
    expected_methods = {"fedavg", f"fedprox_mu_{plan.get('fedprox_mu', 0.01):g}"}
    expected_pairs = {(partition, int(seed)) for partition in plan["partitions"]
                      for seed in plan["seeds"]}
    actual_pairs = {(row["partition"], int(row["seed"])) for row in source["runs"]}
    if actual_pairs != expected_pairs or any(
            {row["method"] for row in source["runs"]
             if (row["partition"], int(row["seed"])) == pair} != expected_methods
            for pair in expected_pairs):
        raise ValueError("replicate run rows do not match the declared seed/partition/method matrix")

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "configs").mkdir(exist_ok=True)
    central_by_seed: dict[int, dict] = {}
    manifest_hashes = {}
    partition_names = plan["partitions"]
    for seed in plan["seeds"]:
        seed = int(seed)
        selected = [row for row in source["runs"] if int(row["seed"]) == seed]
        reference_result = None
        reference_config = None
        reference_data = None
        reference_hashes = None
        for row in selected:
            result_path = matrix_root / row["partition"] / f"seed-{seed}" / "experiment_results.json"
            result = read_json(result_path)
            config = result["config"]
            if (int(config["seed"]) != seed or config["partition"] != row["partition"]
                    or int(config["split_seed"]) != int(plan["fixed_split_seed"])):
                raise ValueError(f"replicate metadata mismatch: {result_path}")
            data_dir = Path(config["output_dir"]) / "data"
            hashes = {split: __import__("hashlib").sha256(
                (data_dir / f"{split}.json").read_bytes()).hexdigest()
                for split in ("train", "validation", "test")}
            if reference_hashes is None:
                reference_hashes, reference_config = hashes, config
                reference_result, reference_data = result, data_dir
            elif hashes != reference_hashes:
                raise ValueError(f"seed {seed} has different train/validation/test files across partitions")
            method_name = row["method"]
            metrics = result["models"][method_name]["global_test"]
            if abs(float(metrics["accuracy"]) - float(row["accuracy"])) > 1e-12:
                raise ValueError(f"summary accuracy differs from run JSON: {result_path} / {method_name}")
            if abs(float(metrics["macro_f1"]) - float(row["macro_f1"])) > 1e-12:
                raise ValueError(f"summary macro-F1 differs from run JSON: {result_path} / {method_name}")

        baseline_dir = output_root / f"seed-{seed}"
        base_config = dict(reference_config)
        config = normalize_centralized_config(
            base_config, baseline_dir, f"centralized-repeated-seed-{seed}")
        config_path = output_root / "configs" / f"centralized-seed-{seed}.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        data_dir = baseline_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in ("train.json", "validation.json", "test.json", "summary.json", "partition-iid.json"):
            shutil.copy2(reference_data / name, data_dir / name)
        copied_hashes = assert_manifests_match(data_dir, reference_data)
        manifest_hashes[str(seed)] = copied_hashes

        result_path = baseline_dir / "centralized_result.json"
        if result_path.is_file():
            result = read_json(result_path)
            if result.get("config") != config:
                raise ValueError(f"existing baseline config differs for seed {seed}")
            print(f"seed {seed}: reusing validated centralized run", flush=True)
        else:
            log_path = output_root / "logs" / f"seed-{seed}.log"
            print(f"training pooled baseline for seed {seed}", flush=True)
            run_logged([sys.executable, "-u", "-m", "federated.learning.run_experiment",
                        "--config", str(config_path)], log_path)
            produced = baseline_dir / "experiment_results.json"
            if not produced.is_file():
                raise FileNotFoundError(f"centralized training produced no result: {produced}")
            produced.replace(result_path)
            result = read_json(result_path)
        if result.get("config") != config or set(result.get("models", {})) != {"centralized"}:
            raise ValueError(f"centralized run does not match the requested protocol for seed {seed}")
        central_by_seed[seed] = result["models"]["centralized"]
        (baseline_dir / "manifest-hashes.json").write_text(
            json.dumps(copied_hashes, indent=2), encoding="utf-8")
    (output_root / "manifest-hashes.json").write_text(
        json.dumps(manifest_hashes, indent=2), encoding="utf-8")
    return central_by_seed


def summarize_rows(rows: list[dict]) -> dict:
    partitions = sorted({row["partition"] for row in rows})
    fields = [field for field in FIELDS if field not in {"seed", "partition", "test_samples"}]
    return {partition: {field: summarize_metric(
        [row for row in rows if row["partition"] == partition], field) for field in fields}
        for partition in partitions}


def make_report(rows: list[dict], summary: dict, plan: dict) -> str:
    train_cap = plan.get("max_train_per_class", "declared")
    validation_cap = plan.get("max_validation_per_class", "declared")
    test_cap = plan.get("max_test_per_class", "declared")
    lines = ["# Pooled centralized, FedAvg, and FedProx comparison", "",
             f"- Paired records: {len(rows)} across {len(plan['seeds'])} seeds and {len(plan['partitions'])} partitions.",
             f"- Fixed split seed: {plan['fixed_split_seed']}; {rows[0]['test_samples']} test images per seed.",
             f"- Training: {plan['rounds']} federated rounds x {plan['local_epochs']} local epoch(s); pooled training uses {plan['rounds'] * plan['local_epochs']} epochs.",
             f"- The same pooled CNN baseline per seed is reused across the {len(plan['partitions'])} selected farm partition(s).",
             f"- Reported spread is population SD across {len(plan['seeds'])} training/partition seeds, conditional on one fixed held-out split.",
             "", "## Test-set metrics by partition", "",
             "| Partition | Central accuracy | FedAvg accuracy | FedProx accuracy | Central macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for partition, fields in summary.items():
        values = []
        for field in ("central_accuracy", "fedavg_accuracy", "fedprox_accuracy",
                      "central_macro_f1", "fedavg_macro_f1", "fedprox_macro_f1"):
            stats = fields[field]
            values.append(f"{stats['mean']:.4f} +/- {stats['population_sd']:.4f}")
        lines.append(f"| {partition} | " + " | ".join(values) + " |")
    lines += ["", "## Paired accuracy differences", "",
              "Positive central-minus-federated values mean the pooled model scored higher on the same seed/test split.",
              "", "| Partition | Central - FedAvg | Central - FedProx | FedProx - FedAvg |",
              "|---|---:|---:|---:|"]
    for partition, fields in summary.items():
        names = ("central_minus_fedavg_accuracy", "central_minus_fedprox_accuracy",
                 "fedprox_minus_fedavg_accuracy")
        values = [f"{fields[name]['mean']:.4f} +/- {fields[name]['population_sd']:.4f}" for name in names]
        lines.append(f"| {partition} | " + " | ".join(values) + " |")
    lines += ["", "## Protocol and limitations", "",
              "Every centralized run uses the complete pooled training manifest; the federated methods train on the same examples split among three simulated farms. All three use the same initial seed, CNN, optimizer, learning rate, and total per-example epoch exposure. Minibatch order/count and optimization trajectories differ by architecture. The split is duplicate-safe and shared; test labels are not used in training or selection.",
             "", f"The 39-class task uses a class-capped subset ({train_cap} training, {validation_cap} validation, and {test_cap} test images per class), {plan['pooled_epochs']} pooled training epochs, and one workstation. The {len(plan['seeds'])} seeds vary initialization and client allocation, not the fixed holdout. These metrics are preliminary and do not establish field diagnostic performance, external-farm generalization, or privacy. The application must remain a research demonstration until validation and calibration criteria are met.",
              "", "## Artifacts", "",
              "`runs.csv` and `summary.json` contain paired metrics. `seed-*/` contains each pooled run, exact manifests, checkpoint, and result JSON; `configs/` and `logs/` preserve execution settings and output.", ""]
    for row in rows:
        lines.append(f"<!-- seed={row['seed']} partition={row['partition']} central={row['central_accuracy']:.6f} fedavg={row['fedavg_accuracy']:.6f} fedprox={row['fedprox_accuracy']:.6f} -->")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, default=Path("federated/results/repeated-seed"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    matrix_root = project_path(args.matrix_root)
    output_root = project_path(args.output_dir) if args.output_dir else matrix_root / OUTPUT_NAME
    central = run_baselines(matrix_root, output_root)
    source = read_json(matrix_root / "replicate-summary.json")
    rows = build_repeated_training_rows(source, central)
    summary = summarize_rows(rows)
    with (output_root / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    first_partition = source["plan"]["partitions"][0]
    first_seed = int(source["plan"]["seeds"][0])
    source_run = read_json(matrix_root / first_partition / f"seed-{first_seed}" / "experiment_results.json")
    source_config = source_run["config"]
    plan = {**source["plan"], "test_samples": rows[0]["test_samples"],
            "architecture": source_config.get("architecture", "leaf_cnn"),
            "local_epochs": int(source_config["local_epochs"]),
            "pooled_epochs": int(source_config["rounds"]) * int(source_config["local_epochs"]),
            "max_train_per_class": source_config.get("max_train_per_class"),
            "max_validation_per_class": source_config.get("max_validation_per_class"),
            "max_test_per_class": source_config.get("max_test_per_class")}
    (output_root / "REPORT.md").write_text(make_report(rows, summary, plan), encoding="utf-8")
    payload = {"schema_version": 1, "experiment_type": "centralized_replicate_comparison",
               "status": "complete", "generated_at": datetime.now(timezone.utc).isoformat(),
               "protocol": plan, "rows": rows, "summary": summary,
               "result_directory": str(output_root.relative_to(ROOT))}
    (output_root / "centralized-replicate-comparison-latest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Paired {len(rows)} rows. Report: {output_root / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
