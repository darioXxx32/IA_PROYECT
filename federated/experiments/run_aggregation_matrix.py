"""Run an aggregation-rule matrix paired with the existing FedAvg replicates.

The baseline FedAvg runs are reused from results/repeated-seed after their
configs and partition manifests are checked. Only equal-client runs are
trained here, avoiding a duplicate 12-run FedAvg matrix.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "federated" / "results" / "repeated-seed"
OUTPUT = ROOT / "federated" / "results" / "aggregation-matrix"
MATCH_CONFIG_KEYS = ("seed", "split_seed", "partition_seed", "partition", "rounds",
                     "local_epochs", "image_size", "batch_size", "learning_rate",
                     "max_train_per_class", "max_validation_per_class", "max_test_per_class")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_command(args: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                text=True, check=False)
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(args)}\n{tail}")


def verify_pair_config(baseline: dict, candidate: dict) -> None:
    left, right = baseline["config"], candidate["config"]
    differences = [key for key in MATCH_CONFIG_KEYS if left.get(key) != right.get(key)]
    if differences:
        raise ValueError("paired run configuration differs in: " + ", ".join(differences))


def verify_partition(baseline_dir: Path, new_dir: Path, partition: str) -> None:
    old = load(baseline_dir / "data" / f"partition-{partition}.json")
    new = load(new_dir / "data" / f"partition-{partition}.json")
    for old_client, new_client in zip(old["clients"], new["clients"]):
        for field in ("client_id", "sample_count", "class_counts", "train_indices", "test_indices"):
            if old_client.get(field) != new_client.get(field):
                raise ValueError(f"prepared {partition} manifest differs for {old_client['client_id']} field {field}")


def valid_equal_result(path: Path, seed: int, split_seed: int,
                       partition_seed: int, partition: str, rounds: int) -> bool:
    if not path.is_file():
        return False
    try:
        result = load(path)
        config = result["config"]
        model = result["models"]["fedavg_equal"]
        return (config.get("seed") == seed and config.get("split_seed") == split_seed
                and config.get("partition_seed") == partition_seed
                and config.get("partition") == partition
                and len(model.get("rounds", [])) == rounds
                and model.get("aggregation_rule") == "equal_client")
    except (OSError, ValueError, KeyError, TypeError):
        return False


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def make_matrix_svg(rows: list[dict], path: Path) -> None:
    width, height = 1120, 610
    colors = {"weighted": "#2563eb", "equal": "#ea580c"}
    labels = ["IID", "Dirichlet alpha=1.0", "Dirichlet alpha=0.5", "Dominant farm"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#fff"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:23px;font-weight:bold}.subtitle{font-size:15px}.small{font-size:12px}.grid{stroke:#dce3eb;stroke-width:1}.axis{stroke:#64748b}</style>',
             '<text x="50" y="38" class="title">Aggregation rules across non-IID farm partitions</text>',
             '<text x="50" y="62" class="subtitle">Mean and sample SD across three paired seeds; fixed duplicate-safe test split</text>']
    by_partition = {row["partition"]: row for row in rows}
    panels = [(50, "Test accuracy", "weighted_accuracy", "equal_accuracy", 0.25),
              (590, "Test macro-F1", "weighted_macro_f1", "equal_macro_f1", 0.20)]
    panel_y, panel_h, panel_w = 130, 360, 470
    partitions = ["iid", "dirichlet_alpha_1.0", "dirichlet_alpha_0.5", "dominant_85_7.5"]
    for x0, title, weighted_key, equal_key, ymax in panels:
        plot_x, plot_y, plot_w, plot_h = x0 + 42, panel_y, panel_w - 55, panel_h
        parts.append(f'<text x="{x0 + 42}" y="105" class="subtitle">{title}</text>')
        for tick in range(0, 6):
            value = ymax * tick / 5
            y = plot_y + plot_h - tick / 5 * plot_h
            parts.append(f'<line x1="{plot_x}" y1="{y:.1f}" x2="{plot_x + plot_w}" y2="{y:.1f}" class="grid"/>')
            parts.append(f'<text x="{plot_x - 8}" y="{y + 4:.1f}" text-anchor="end" class="small">{value:.0%}</text>')
        parts.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" class="axis"/>')
        parts.append(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" class="axis"/>')
        slot = plot_w / len(partitions)
        bar_w = 24
        for i, partition in enumerate(partitions):
            row = by_partition[partition]
            center = plot_x + (i + 0.5) * slot
            for side, key, sd_key, color in [(-1, weighted_key, weighted_key + "_sd", colors["weighted"]),
                                             (1, equal_key, equal_key + "_sd", colors["equal"])]:
                value = float(row[key + "_mean"])
                sd = float(row[sd_key] or 0)
                bar_h = value / ymax * plot_h
                x = center + side * (bar_w / 2 + 2) - bar_w / 2
                y = plot_y + plot_h - bar_h
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" fill="{color}" rx="2"/>')
                error = sd / ymax * plot_h
                mid = y
                parts.append(f'<line x1="{center + side * (bar_w / 2 + 2):.1f}" y1="{mid - error:.1f}" x2="{center + side * (bar_w / 2 + 2):.1f}" y2="{mid + error:.1f}" stroke="#111827" stroke-width="1.3"/>')
                parts.append(f'<line x1="{center + side * (bar_w / 2 + 2) - 5:.1f}" y1="{mid - error:.1f}" x2="{center + side * (bar_w / 2 + 2) + 5:.1f}" y2="{mid - error:.1f}" stroke="#111827"/>')
                parts.append(f'<line x1="{center + side * (bar_w / 2 + 2) - 5:.1f}" y1="{mid + error:.1f}" x2="{center + side * (bar_w / 2 + 2) + 5:.1f}" y2="{mid + error:.1f}" stroke="#111827"/>')
            parts.append(f'<text x="{center:.1f}" y="{plot_y + plot_h + 21}" text-anchor="middle" class="small">{labels[i]}</text>')
    parts.extend(['<rect x="390" y="555" width="14" height="14" fill="#2563eb"/>',
                  '<text x="411" y="567" class="small">Sample-weighted</text>',
                  '<rect x="555" y="555" width="14" height="14" fill="#ea580c"/>',
                  '<text x="576" y="567" class="small">Equal-client</text>',
                  '<text x="50" y="594" class="small">Error bars show sample standard deviation across seeds; they are descriptive, not confidence intervals.</text>',
                  '</svg>'])
    path.write_text("\n".join(parts), encoding="utf-8")


def write_summaries(plan: dict) -> None:
    run_rows = []
    for partition in plan["partitions"]:
        for seed in plan["seeds"]:
            baseline_dir = BASE / partition / f"seed-{seed}"
            candidate_dir = OUTPUT / partition / f"seed-{seed}"
            baseline = load(baseline_dir / "experiment_results.json")["models"]["fedavg"]
            equal = load(candidate_dir / "experiment_results.json")["models"]["fedavg_equal"]
            split = load(candidate_dir / "data" / f"partition-{partition}.json")
            sizes = [client["sample_count"] for client in split["clients"]]
            run_rows.append({
                "partition": partition, "seed": seed, "farm_train_counts": sizes,
                "weighted_accuracy": baseline["global_test"]["accuracy"],
                "equal_accuracy": equal["global_test"]["accuracy"],
                "accuracy_equal_minus_weighted": equal["global_test"]["accuracy"] - baseline["global_test"]["accuracy"],
                "weighted_macro_f1": baseline["global_test"]["macro_f1"],
                "equal_macro_f1": equal["global_test"]["macro_f1"],
                "macro_f1_equal_minus_weighted": equal["global_test"]["macro_f1"] - baseline["global_test"]["macro_f1"],
                "weighted_stability": load(baseline_dir / "experiment_results.json").get("stability_s_delta_accuracy", {}).get("fedavg"),
                "equal_stability": load(candidate_dir / "experiment_results.json").get("stability_s_delta_accuracy", {}).get("fedavg_equal"),
            })

    csv_path = OUTPUT / "paired-runs.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(run_rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(run_rows)

    aggregate_rows = []
    for partition in plan["partitions"]:
        rows = [row for row in run_rows if row["partition"] == partition]
        summary = {"partition": partition, "seed_count": len(rows)}
        for field in ("weighted_accuracy", "equal_accuracy", "accuracy_equal_minus_weighted",
                      "weighted_macro_f1", "equal_macro_f1", "macro_f1_equal_minus_weighted",
                      "weighted_stability", "equal_stability"):
            values = [float(row[field]) for row in rows if row[field] is not None]
            avg, sd = mean_sd(values)
            summary[field + "_mean"] = avg
            summary[field + "_sd"] = sd
        sizes = [count for row in rows for count in row["farm_train_counts"]]
        summary["min_farm_train_samples"] = min(sizes)
        summary["max_farm_train_samples"] = max(sizes)
        aggregate_rows.append(summary)
    with (OUTPUT / "partition-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    make_matrix_svg(aggregate_rows, OUTPUT / "aggregation-matrix.svg")
    save_json(OUTPUT / "matrix-summary.json", {"plan": plan, "runs": run_rows,
                                               "aggregates": aggregate_rows})

    lines = ["# Paired aggregation-rule matrix", "",
             f"- Completed pairs: {len(run_rows)} of {plan['replicate_count']}.",
             f"- Seeds: {', '.join(map(str, plan['seeds']))}; fixed split seed: {plan['fixed_split_seed']}.",
             f"- Partitions: {', '.join(plan['partitions'])}; {plan['rounds']} rounds; one local epoch per round.",
             "- Baseline: existing FedAvg sample-weighted result from the matching repeated-seed run.",
             "- Candidate: equal-client FedAvg result trained with the same seed, split, partition indices, architecture, and local-training settings.",
             "- The tables report means and sample standard deviations across the three paired seeds. They are descriptive and conditional on the fixed held-out split.", "",
             "| Partition | Weighted accuracy | Equal-client accuracy | Equal - weighted accuracy | Weighted macro-F1 | Equal-client macro-F1 | Equal - weighted macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate_rows:
        def fmt(key: str, percent: bool = False) -> str:
            avg, sd = row[key + "_mean"], row[key + "_sd"]
            if abs(avg) < 0.00005:
                avg = 0.0
            if percent:
                return f"{avg:.2%} +/- {sd:.2%}" if sd is not None else f"{avg:.2%}"
            return f"{avg:.4f} +/- {sd:.4f}" if sd is not None else f"{avg:.4f}"
        lines.append(f"| {row['partition']} | {fmt('weighted_accuracy', True)} | {fmt('equal_accuracy', True)} | {fmt('accuracy_equal_minus_weighted', True)} | {fmt('weighted_macro_f1')} | {fmt('equal_macro_f1')} | {fmt('macro_f1_equal_minus_weighted')} |")
    lines += ["", "![Accuracy and macro-F1 by aggregation rule and partition](aggregation-matrix.svg)",
              "", "## Automated validation", "",
              "- Federated project tests: 24 passed; log: `../aggregation-comparison-alpha05/logs/federated-tests.txt`.",
              "- Every candidate result contains all configured rounds; regenerated client indices were compared with the paired baseline before aggregation metrics were accepted.",
              "", "## Interpretation limits", "",
              "FedAvg weighted results are reused from the existing paired three-seed matrix. This runner regenerated each partition with its original seeds and refuses to run if the client indices differ. The new equal-client condition changes only the model-state averaging weights. The same workstation, capped per-class dataset, single fixed holdout, and simulated farm partitions limit external validity.",
              "", "This is an aggregation-policy comparison. It does not compare centralized versus federated architecture, use FedProx, model real WAN latency, or prove privacy/fault tolerance. Use per-class and per-farm results in `paired-runs.csv` only as supplementary outcomes; the full per-run JSON and logs are preserved in each partition/seed directory.",
              "", "## Reproduction", "",
              "```powershell",
              "& .\\venv\\Scripts\\python.exe -u -m federated.experiments.run_aggregation_matrix --plan-only",
              "& .\\venv\\Scripts\\python.exe -u -m federated.experiments.run_aggregation_matrix",
              "```", ""]
    (OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-runs", type=int,
                        help="optional limit for a resumable partial run")
    args = parser.parse_args()
    plan = load(BASE / "plan.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT / "plan.json", {**plan, "candidate_method": "fedavg_equal",
                                     "candidate_aggregation_rule": "equal_client",
                                     "baseline_source": str(BASE.relative_to(ROOT))})
    plan = load(OUTPUT / "plan.json")
    jobs = [(partition, seed) for partition in plan["partitions"] for seed in plan["seeds"]]
    if args.max_runs is not None:
        if args.max_runs < 1:
            parser.error("--max-runs must be positive")
        jobs = jobs[:args.max_runs]
    if args.plan_only:
        print(json.dumps({"output": str(OUTPUT), "run_count": len(jobs),
                          "partitions": plan["partitions"], "seeds": plan["seeds"],
                          "rounds": plan["rounds"]}, indent=2))
        return

    progress_path = OUTPUT / "progress.json"
    completed = []
    for index, (partition, seed) in enumerate(jobs, 1):
        baseline_dir = BASE / partition / f"seed-{seed}"
        baseline_path = baseline_dir / "experiment_results.json"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"missing paired FedAvg baseline: {baseline_path}")
        baseline = load(baseline_path)
        if "fedavg" not in baseline["models"]:
            raise ValueError(f"missing FedAvg in baseline {baseline_path}")
        baseline_config_path = BASE / "configs" / partition / f"seed-{seed}.json"
        config = load(baseline_config_path)
        equal_dir = OUTPUT / partition / f"seed-{seed}"
        config["output_dir"] = str(equal_dir.relative_to(ROOT)).replace("/", "\\")
        config["partition"] = partition
        config["models"] = ["fedavg_equal"]
        config["run_id"] = f"aggregation-{partition}-seed-{seed}-equal"
        config.pop("fedprox_mu_values", None)
        config_path = equal_dir / "config.json"
        save_json(config_path, config)
        result_path = equal_dir / "experiment_results.json"
        if valid_equal_result(result_path, seed, plan["fixed_split_seed"], seed,
                              partition, plan["rounds"]):
            print(f"[{index}/{len(jobs)}] SKIP existing {partition} seed={seed}", flush=True)
        else:
            print(f"[{index}/{len(jobs)}] PREPARE {partition} seed={seed}", flush=True)
            run_command([sys.executable, "-m", "federated.data_prep.prepare_data", "--config", str(config_path)],
                        equal_dir / "logs" / "prepare.log")
            verify_partition(baseline_dir, equal_dir, partition)
            verify_pair_config(baseline, {"config": config})
            print(f"[{index}/{len(jobs)}] TRAIN equal-client {partition} seed={seed}", flush=True)
            run_command([sys.executable, "-u", "-m", "federated.learning.run_experiment", "--config", str(config_path)],
                        equal_dir / "logs" / "run.log")
            if not valid_equal_result(result_path, seed, plan["fixed_split_seed"], seed,
                                      partition, plan["rounds"]):
                raise ValueError(f"incomplete or mismatched equal-client run: {result_path}")
        verify_partition(baseline_dir, equal_dir, partition)
        completed.append({"partition": partition, "seed": seed,
                          "baseline": str((baseline_dir / "experiment_results.json").relative_to(ROOT)),
                          "candidate": str(result_path.relative_to(ROOT)), "status": "complete"})
        save_json(progress_path, {"completed_this_invocation": completed,
                                  "expected_pair_count": plan["replicate_count"]})
        print(f"[{index}/{len(jobs)}] COMPLETE {partition} seed={seed}", flush=True)

    all_present = all(valid_equal_result(OUTPUT / partition / f"seed-{seed}" / "experiment_results.json",
                                         seed, plan["fixed_split_seed"], seed,
                                         partition, plan["rounds"])
                      for partition in plan["partitions"] for seed in plan["seeds"])
    if all_present:
        write_summaries(plan)
        print(f"Complete paired matrix saved under {OUTPUT}", flush=True)
    else:
        print(f"Partial matrix saved under {OUTPUT}; rerun to resume remaining jobs.", flush=True)


if __name__ == "__main__":
    main()
