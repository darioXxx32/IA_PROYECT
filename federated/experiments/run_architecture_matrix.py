"""Run a matched fixed-versus-rotating HTTP CNN matrix on one workstation."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from federated.analysis.summarize_replicates import partition_diagnostics


ROOT = Path(__file__).resolve().parents[2]


def summarize(rows: list[dict], field: str) -> dict:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "population_sd": statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=Path("federated/configs/config-architecture-smoke.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261118, 20261119, 20261120])
    parser.add_argument("--partitions", nargs="+", default=["iid", "dirichlet_alpha_1.0", "dirichlet_alpha_0.5"])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--train-per-class", type=int, default=25)
    parser.add_argument("--validation-per-class", type=int, default=8)
    parser.add_argument("--test-per-class", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--output-dir", type=Path, default=Path("federated/results/architecture-matrix"))
    args = parser.parse_args()
    for name, value in (("rounds", args.rounds), ("local_epochs", args.local_epochs),
                        ("train-per-class", args.train_per_class),
                        ("validation-per-class", args.validation_per_class),
                        ("test-per-class", args.test_per_class)):
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.timeout <= 0 or not args.seeds or not args.partitions:
        parser.error("timeout must be positive and seeds/partitions cannot be empty")

    base_path = args.base_config if args.base_config.is_absolute() else ROOT / args.base_config
    output_root = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    base = json.loads(base_path.read_text(encoding="utf-8"))
    matrix_rows: list[dict] = []
    plan = [(seed, partition) for partition in args.partitions for seed in args.seeds]

    for index, (seed, partition) in enumerate(plan, start=1):
        key = f"{partition}-seed-{seed}"
        pair_dir = output_root / key
        config = dict(base)
        config.update({"seed": seed, "partition_seed": seed, "partition": partition,
                       "rounds": args.rounds, "local_epochs": args.local_epochs,
                       "max_train_per_class": args.train_per_class,
                       "max_validation_per_class": args.validation_per_class,
                       "max_test_per_class": args.test_per_class,
                       "output_dir": str((pair_dir / "prepared").resolve())})
        config_path = output_root / "configs" / f"{key}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        log_path = output_root / "logs" / f"{key}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "federated.experiments.run_architecture_comparison",
                   "--config", str(config_path), "--partition", partition,
                   "--algorithm", "fedavg", "--aggregation-rule", "sample_weighted",
                   "--timeout", str(args.timeout), "--output-dir", str(pair_dir)]
        print(f"[{index}/{len(plan)}] {key}: fixed + rotating", flush=True)
        with log_path.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=ROOT, stdout=stream,
                                       stderr=subprocess.STDOUT, text=True, check=False)
        if completed.returncode:
            (output_root / "progress.json").write_text(json.dumps({
                "completed": matrix_rows, "failed_key": key, "log": str(log_path),
                "updated_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
            raise SystemExit(f"pair {key} failed ({completed.returncode}); see {log_path}")
        comparisons = list(pair_dir.glob("comparison-*.json"))
        if len(comparisons) != 1:
            raise RuntimeError(f"expected one comparison JSON in {pair_dir}; found {len(comparisons)}")
        row = json.loads(comparisons[0].read_text(encoding="utf-8"))
        row.update({"seed": seed, "partition": partition,
                    "config_file": str(config_path.relative_to(ROOT)),
                    "comparison_file": str(comparisons[0].relative_to(ROOT)),
                    "log_file": str(log_path.relative_to(ROOT))})
        matrix_rows.append(row)
        (output_root / "progress.json").write_text(json.dumps({
            "completed": matrix_rows, "planned_pairs": len(plan),
            "updated_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")

    fields = ["seed", "partition", "architecture", "rounds", "test_samples",
              "fixed_accuracy", "rotating_accuracy", "accuracy_delta_rotating_minus_fixed",
              "fixed_macro_f1", "rotating_macro_f1", "macro_f1_delta_rotating_minus_fixed",
              "fixed_http_entity_body_bytes", "rotating_peer_http_entity_body_bytes",
              "fixed_elapsed_seconds", "rotating_elapsed_seconds", "final_model_max_abs_difference",
              "final_model_exact_match", "config_file", "comparison_file", "log_file"]
    with (output_root / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(matrix_rows)

    grouped = {partition: [row for row in matrix_rows if row["partition"] == partition]
               for partition in args.partitions}
    summary = {partition: {metric: summarize(rows, metric) for metric in (
        "fixed_accuracy", "rotating_accuracy", "accuracy_delta_rotating_minus_fixed",
        "fixed_macro_f1", "rotating_macro_f1", "macro_f1_delta_rotating_minus_fixed",
        "fixed_elapsed_seconds", "rotating_elapsed_seconds")}
        for partition, rows in grouped.items()}
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    partition_rows = []
    for row in matrix_rows:
        config = json.loads((ROOT / row["config_file"]).read_text(encoding="utf-8"))
        data_dir = Path(config["output_dir"]) / "data"
        manifest = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
        diagnostic = partition_diagnostics(data_dir / f"partition-{row['partition']}.json",
                                           manifest["classes"])
        partition_rows.append({"seed": row["seed"], "partition": row["partition"],
                               "sample_counts": diagnostic["sample_counts"],
                               "mean_pairwise_jensen_shannon_bits": diagnostic["mean_pairwise_jensen_shannon_bits"],
                               "mean_normalized_client_entropy": diagnostic["mean_normalized_client_entropy"],
                               "split_counts": manifest["split_counts"],
                               "split_seed": config["split_seed"],
                               "partition_seed": config["partition_seed"]})
    (output_root / "partition-diagnostics.json").write_text(
        json.dumps(partition_rows, indent=2), encoding="utf-8")
    with (output_root / "partition-diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(partition_rows[0]))
        writer.writeheader()
        writer.writerows(partition_rows)

    report = ["# Matched fixed-versus-rotating HTTP architecture matrix", "",
              f"- Completed paired runs: {len(matrix_rows)}/{len(plan)}.",
              f"- Seeds: {', '.join(map(str, args.seeds))}.",
              f"- Partitions: {', '.join(args.partitions)}.",
              f"- Common budget: {args.rounds} rounds, {args.local_epochs} local epoch(s), "
              f"up to {args.train_per_class} train, {args.validation_per_class} validation, and "
              f"{args.test_per_class} test images per class.",
              "- The image split seed is held fixed from the base configuration; the farm partition and model seed vary by replicate.",
              "- Every pair runs on the same workstation as independent localhost processes.", "",
              "| Partition | n | Fixed accuracy mean ± SD | Rotating accuracy mean ± SD | Δ accuracy mean ± SD | Fixed macro-F1 mean ± SD | Rotating macro-F1 mean ± SD | Exact final-state pairs |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for partition, rows in grouped.items():
        cells = []
        for metric in ("fixed_accuracy", "rotating_accuracy", "accuracy_delta_rotating_minus_fixed",
                       "fixed_macro_f1", "rotating_macro_f1"):
            stats = summarize(rows, metric)
            cells.append("—" if stats["mean"] is None else f"{stats['mean']:.4f} ± {stats['population_sd']:.4f}")
        exact = sum(bool(row["final_model_exact_match"]) for row in rows)
        report.append(f"| {partition} | {len(rows)} | " + " | ".join(cells) + f" | {exact}/{len(rows)} |")
    report += ["", "## Partition checks", "",
               "Class distributions were read from each generated farm partition. Mean pairwise Jensen-Shannon divergence (JSD) is reported in bits; zero denotes identical client label distributions. Normalized entropy is mean client label entropy divided by the maximum entropy for 39 classes.",
               "", "| Partition | Mean pairwise JSD (bits) | Mean normalized client entropy | Training examples across farms |",
               "|---|---:|---:|---:|"]
    for partition in args.partitions:
        group = [row for row in partition_rows if row["partition"] == partition]
        jsd = statistics.mean(row["mean_pairwise_jensen_shannon_bits"] for row in group)
        entropy = statistics.mean(row["mean_normalized_client_entropy"] for row in group)
        counts = [sum(row["sample_counts"]) for row in group]
        report.append(f"| {partition} | {jsd:.4f} | {entropy:.4f} | {min(counts)}–{max(counts)} |")
    report += ["", "Per-seed counts, split counts, and seeds are in `partition-diagnostics.csv` and `partition-diagnostics.json`. The validation/test split seed remains fixed while model and farm-partition seeds vary.",
               "", "## Interpretation limits", "",
               "This matrix compares the two implemented message/aggregation paths under matched settings. Its accuracy and macro-F1 describe only the declared local dataset subset, seeds, partitions, and training budget. They are not evidence of field diagnostic quality. Timing is local single-run process timing, not a throughput benchmark. HTTP byte accounting excludes headers and TCP/IP framing; the rotating path has a distinct bootstrap and artifact-retrieval boundary recorded in each paired report.",
               "", "## Artifacts", "",
               "Each row in `runs.csv` points to its config, pairwise JSON, and log. Pair folders retain the architecture result JSONs, checkpoints, node journals, and individual reports.", ""]
    (output_root / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Completed {len(matrix_rows)}/{len(plan)} pairs. Report: {output_root / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
