"""Add one pooled CNN baseline per seed to a completed architecture matrix."""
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
    assert_manifests_match, build_three_way_rows, normalize_centralized_config,
    summarize_by_partition,
)


ROOT = Path(__file__).resolve().parents[2]
METRIC_FIELDS = ["central_accuracy", "central_macro_f1", "fixed_accuracy", "fixed_macro_f1",
                 "rotating_accuracy", "rotating_macro_f1"]
DIFFERENCE_FIELDS = ["central_minus_fixed_accuracy", "central_minus_rotating_accuracy",
                     "rotating_minus_fixed_accuracy", "central_minus_fixed_macro_f1",
                     "central_minus_rotating_macro_f1", "rotating_minus_fixed_macro_f1"]


def comparison_csv_fields() -> list[str]:
    return ["seed", "partition", "test_samples", *METRIC_FIELDS, *DIFFERENCE_FIELDS]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def run_logged(command: list[str], logfile: Path) -> None:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); inspect {logfile}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_matrix_artifacts(rows: list[dict]) -> None:
    """Reject stale/mismatched CSV rows before spending time on pooled training."""
    required = {"seed", "partition", "config_file", "comparison_file", "test_samples",
                "rounds", "fixed_accuracy", "rotating_accuracy", "fixed_macro_f1",
                "rotating_macro_f1"}
    seen = set()
    reference_settings = None
    for row in rows:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"architecture matrix row is missing columns: {sorted(missing)}")
        seed, partition = int(row["seed"]), row["partition"]
        if (seed, partition) in seen:
            raise ValueError(f"duplicate architecture matrix pair: seed={seed}, partition={partition}")
        seen.add((seed, partition))
        config = read_json(project_path(row["config_file"]))
        comparison = read_json(project_path(row["comparison_file"]))
        matched = comparison.get("matched_config", {})
        settings = (config.get("architecture"), config.get("optimizer"),
                    config.get("learning_rate"), config.get("batch_size"),
                    config.get("image_size"), config.get("local_epochs"),
                    config.get("rounds"), config.get("split_seed"),
                    config.get("max_train_per_class"), config.get("max_validation_per_class"),
                    config.get("max_test_per_class"))
        if reference_settings is None:
            reference_settings = settings
        elif settings != reference_settings:
            raise ValueError(f"architecture matrix training settings differ at seed={seed}, partition={partition}")
        expected = {"seed": seed,
                    "rounds": int(row["rounds"]), "split_seed": int(config["split_seed"]),
                    "local_epochs": int(config["local_epochs"])}
        differences = [name for name, value in expected.items()
                       if matched.get(name) != value]
        if differences:
            raise ValueError(f"comparison JSON/config mismatch for seed={seed}, partition={partition}: "
                             + ", ".join(differences))
        if comparison.get("partition") != partition or config.get("partition") != partition:
            raise ValueError(f"partition mismatch for seed={seed}, partition={partition}")
        for csv_name, json_name in (("fixed_accuracy", "fixed_accuracy"),
                                    ("rotating_accuracy", "rotating_accuracy"),
                                    ("fixed_macro_f1", "fixed_macro_f1"),
                                    ("rotating_macro_f1", "rotating_macro_f1")):
            if abs(float(row[csv_name]) - float(comparison[json_name])) > 1e-12:
                raise ValueError(f"CSV/JSON metric mismatch for {csv_name}, seed={seed}, partition={partition}")
        if int(comparison["test_samples"]) != int(row["test_samples"]):
            raise ValueError(f"test sample count mismatch for seed={seed}, partition={partition}")


def metric(value: object) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def make_report(rows: list[dict], summary: dict, protocol: dict) -> str:
    lines = ["# Centralized and federated architecture comparison", "",
             f"- Paired seed/partition rows: {len(rows)}.",
             f"- Training seeds: {', '.join(map(str, protocol['seeds']))}.",
             f"- Partitions: {', '.join(protocol['partitions'])}.",
             f"- Shared test split: {protocol['test_samples']} examples; exact manifest SHA-256 checks passed.",
             f"- Budget: {protocol['rounds']} federated rounds × {protocol['local_epochs']} local epochs; "
             f"the pooled model trains for {protocol['pooled_epochs']} epochs.",
             "- One pooled baseline is trained per seed and reused across partition regimes; it trains on all pooled training images.",
             "- The same CNN, optimizer, learning rate, seed, class order, image split, and per-image epoch exposure are used.",
             "", "## Test metrics by farm partition", "",
             "Values are mean ± population SD across the paired seeds. Accuracy and macro-F1 are test-set metrics.",
             "", "| Partition | Central accuracy | Fixed HTTP accuracy | Rotating accuracy | Central macro-F1 | Fixed HTTP macro-F1 | Rotating macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for partition, fields in summary.items():
        cells = []
        for name in ("central_accuracy", "fixed_accuracy", "rotating_accuracy",
                     "central_macro_f1", "fixed_macro_f1", "rotating_macro_f1"):
            stats = fields[name]
            cells.append("—" if stats["mean"] is None else
                         f"{stats['mean']:.4f} ± {stats['population_sd']:.4f}")
        lines.append(f"| {partition} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences", "",
              "Positive central-minus-federated values mean the centralized model scored higher on that metric for the same seed and test split.",
              "", "| Partition | Central − fixed accuracy | Central − rotating accuracy | Rotating − fixed accuracy | Central − fixed macro-F1 | Central − rotating macro-F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for partition, fields in summary.items():
        names = ("central_minus_fixed_accuracy", "central_minus_rotating_accuracy",
                 "rotating_minus_fixed_accuracy", "central_minus_fixed_macro_f1",
                 "central_minus_rotating_macro_f1")
        cells = ["—" if fields[name]["mean"] is None else
                 f"{fields[name]['mean']:.4f} ± {fields[name]['population_sd']:.4f}"
                 for name in names]
        lines.append(f"| {partition} | " + " | ".join(cells) + " |")
    lines += ["", "## Protocol and interpretation limits", "",
              "For each seed, the centralized CNN uses the complete pooled training manifest. The federated paths use the same examples split among three farm partitions and train each local partition for the same total number of epochs across rounds. This matches per-example data exposure, but not the number/order of minibatch optimizer updates or optimization trajectory. The centralized baseline has no network messages, so its training time is not a direct measure of distributed communication efficiency.",
              "",
              "The matrix is a small, class-capped experiment on one workstation. The partitions are simulated from one local dataset, and the test set contains only the declared 312 examples. These results compare this implementation under three seeds; they do not establish field diagnostic quality, privacy, WAN behavior, or general superiority of centralized or federated learning.",
              "", "## Artifacts", "",
              "`runs.csv` contains each paired seed/partition result. `summary.json` stores means and population standard deviations. `centralized/<seed>/` contains the exact run config, split manifests, logs, model, metrics, and checkpoint for the pooled run.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path,
                        default=Path("federated/results/architecture-matrix-20261121"))
    parser.add_argument("--output-dir", type=Path,
                        help="defaults to <matrix-dir>/centralized")
    args = parser.parse_args()
    matrix_dir = project_path(args.matrix_dir)
    output_dir = project_path(args.output_dir) if args.output_dir else matrix_dir / "centralized"
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_csv = matrix_dir / "runs.csv"
    if not matrix_csv.is_file():
        parser.error(f"architecture matrix is missing {matrix_csv}")
    with matrix_csv.open(newline="", encoding="utf-8") as stream:
        matrix_rows = list(csv.DictReader(stream))
    progress_path = matrix_dir / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    if not matrix_rows or len(matrix_rows) != progress.get("planned_pairs", len(matrix_rows)):
        parser.error("the architecture matrix must be complete before adding the centralized baseline")
    matrix_rows = [{**row, "seed": int(row["seed"]), "test_samples": int(row["test_samples"])}
                   for row in matrix_rows]
    validate_matrix_artifacts(matrix_rows)

    seed_rows = {}
    for row in matrix_rows:
        seed_rows.setdefault(row["seed"], row)
    central_by_seed = {}
    all_manifest_hashes = {}
    for index, (seed, matrix_row) in enumerate(sorted(seed_rows.items()), start=1):
        base_config_path = project_path(matrix_row["config_file"])
        base_config = read_json(base_config_path)
        config = normalize_centralized_config(
            base_config, output_dir / f"seed-{seed}", f"centralized-seed-{seed}")
        config_dir = output_dir / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"centralized-seed-{seed}.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        run_output = Path(config["output_dir"])
        data_dir = run_output / "data"
        log_dir = output_dir / "logs"
        reference_dir = Path(base_config["output_dir"]) / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in ("train.json", "validation.json", "test.json", "summary.json",
                     "partition-iid.json"):
            source = reference_dir / name
            if not source.is_file():
                raise FileNotFoundError(f"matrix input is missing its {name}: {source}")
            shutil.copy2(source, data_dir / name)
        hashes = assert_manifests_match(data_dir, reference_dir)
        all_manifest_hashes[str(seed)] = hashes
        result_path = run_output / "centralized_result.json"
        if result_path.is_file():
            saved = read_json(result_path)
            saved_config = saved.get("config", {})
            if saved_config != config:
                raise ValueError(f"saved centralized run config differs for seed {seed}")
            print(f"[{index}/{len(seed_rows)}] seed {seed}: reusing validated baseline", flush=True)
            result = saved
        else:
            log_path = log_dir / f"seed-{seed}-training.log"
            print(f"[{index}/{len(seed_rows)}] seed {seed}: pooled centralized training", flush=True)
            run_logged([sys.executable, "-u", "-m", "federated.learning.run_experiment",
                        "--config", str(config_path)], log_path)
            produced = run_output / "experiment_results.json"
            if not produced.is_file():
                raise FileNotFoundError(f"centralized runner produced no result for seed {seed}")
            produced.replace(result_path)
            result = read_json(result_path)
        if result.get("config") != config or set(result.get("models", {})) != {"centralized"}:
            raise ValueError(f"central result did not match its requested centralized config (seed {seed})")
        central_by_seed[seed] = result["models"]["centralized"]
        (run_output / "manifest-hashes.json").write_text(
            json.dumps(hashes, indent=2), encoding="utf-8")

    rows = build_three_way_rows(matrix_rows, central_by_seed)
    summary = summarize_by_partition(rows)
    with (output_dir / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = comparison_csv_fields()
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "manifest-hashes.json").write_text(
        json.dumps(all_manifest_hashes, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    protocol = {
        "seeds": sorted(seed_rows),
        "partitions": sorted({row["partition"] for row in rows}),
        "rounds": int(matrix_rows[0]["rounds"]),
        "local_epochs": int(read_json(project_path(matrix_rows[0]["config_file"]))["local_epochs"]),
        "pooled_epochs": int(matrix_rows[0]["rounds"]) *
                          int(read_json(project_path(matrix_rows[0]["config_file"]))["local_epochs"]),
        "test_samples": matrix_rows[0]["test_samples"],
        "split_seed": read_json(project_path(matrix_rows[0]["config_file"]))["split_seed"],
        "architecture": read_json(project_path(matrix_rows[0]["config_file"])).get("architecture"),
    }
    report = make_report(rows, summary, protocol)
    report += ("\n## Exact run records\n\n"
               "| Seed | Partition | Central accuracy | Fixed accuracy | Rotating accuracy | Test samples |\n"
               "|---:|---|---:|---:|---:|---:|\n")
    for row in rows:
        report += (f"| {row['seed']} | {row['partition']} | {metric(row['central_accuracy'])} | "
                   f"{metric(row['fixed_accuracy'])} | {metric(row['rotating_accuracy'])} | "
                   f"{row['test_samples']} |\n")
    report_path = output_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    combined = {"schema_version": 1, "experiment_type": "centralized_federated_matrix",
                "status": "complete", "generated_at": datetime.now(timezone.utc).isoformat(),
                "protocol": protocol, "rows": rows, "summary": summary,
                "result_directory": str(output_dir.relative_to(ROOT))}
    combined_path = output_dir / "centralized-comparison-latest.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Completed {len(rows)} paired seed/partition rows. Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
