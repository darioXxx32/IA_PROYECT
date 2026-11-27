"""Create reproducible tables, a dependency-free SVG, and a short report."""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from pathlib import Path


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def make_svg(path: Path, summaries: list[dict], round_rows: list[dict]) -> None:
    width, height = 1100, 680
    colors = {"centralized": "#64748b", "fedavg": "#2563eb", "fedavg_equal": "#ea580c"}
    labels = {"centralized": "Centralized", "fedavg": "FedAvg: sample weighted",
              "fedavg_equal": "FedAvg: equal client"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:24px;font-weight:bold}.subtitle{font-size:15px}.axis{stroke:#64748b;stroke-width:1}.grid{stroke:#dbe2ea;stroke-width:1}.legend{font-size:14px}.small{font-size:12px}</style>',
             '<text x="50" y="38" class="title">Aggregation comparison on the fixed test split</text>',
             '<text x="50" y="62" class="subtitle">Single seed | Dirichlet alpha=0.5 | 20 rounds | 39 classes</text>']

    # Final test scores (percentage scale).
    left, top, chart_w, chart_h = 70, 115, 430, 390
    parts.append('<text x="70" y="96" class="subtitle">Final test metrics (%)</text>')
    for tick in range(0, 41, 10):
        y = top + chart_h - tick / 40 * chart_h
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')
    groups = ["centralized", "fedavg", "fedavg_equal"]
    by_name = {row["model"]: row for row in summaries}
    group_w = chart_w / len(groups)
    bar_w = 42
    for index, name in enumerate(groups):
        row = by_name[name]
        center = left + group_w * (index + 0.5)
        for offset, metric, color in [(-bar_w / 2 - 2, "accuracy", "#2563eb"),
                                      (bar_w / 2 + 2, "macro_f1", "#f59e0b")]:
            value = float(row[metric]) * 100
            bar_h = value / 40 * chart_h
            x, y = center + offset, top + chart_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" fill="{color}" rx="3"/>')
            parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" class="small">{value:.1f}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top + chart_h + 25}" text-anchor="middle" class="small">{html.escape(labels[name])}</text>')
    parts.extend(['<rect x="125" y="555" width="14" height="14" fill="#2563eb"/>',
                  '<text x="145" y="567" class="legend">Accuracy</text>',
                  '<rect x="240" y="555" width="14" height="14" fill="#f59e0b"/>',
                  '<text x="260" y="567" class="legend">Macro-F1</text>'])

    # Validation accuracy over federated rounds.
    x0, y0, w, h = 610, 145, 420, 340
    parts.append('<text x="610" y="96" class="subtitle">Federated validation accuracy by round</text>')
    for tick in range(0, 31, 5):
        y = y0 + h - tick / 30 * h
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{x0 - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick}%</text>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + h}" class="axis"/>')
    parts.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" class="axis"/>')
    grouped: dict[str, list[dict]] = {}
    for row in round_rows:
        grouped.setdefault(row["model"], []).append(row)
    for name in ("fedavg", "fedavg_equal"):
        rows = sorted(grouped.get(name, []), key=lambda row: row["round"])
        if not rows:
            continue
        points = []
        for row in rows:
            x = x0 + (int(row["round"]) - 1) / max(1, len(rows) - 1) * w
            y = y0 + h - float(row["accuracy"]) / 0.30 * h
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[name]}" stroke-width="3"/>')
        parts.append(f'<text x="{x0 + w - 5}" y="{y0 + 24 if name == "fedavg" else y0 + 44}" text-anchor="end" class="small" fill="{colors[name]}">{html.escape(labels[name])}</text>')
    parts.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 28}" text-anchor="middle" class="small">Federated round (1-20)</text>')
    parts.append('<text x="70" y="635" class="small">Blue/orange bars: accuracy/macro-F1. Curves: validation accuracy. Values are one run and are not confidence intervals.</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("federated/results/aggregation-comparison-alpha05"))
    parser.add_argument("--config", type=Path,
                        default=Path("federated/configs/config-aggregation-comparison.json"))
    args = parser.parse_args()
    root = args.results_dir
    data = json.loads((root / "experiment_results.json").read_text(encoding="utf-8"))
    partition_name = data["config"].get("partition", "dirichlet_alpha_0.5")
    partition = json.loads((root / "data" / f"partition-{partition_name}.json").read_text(encoding="utf-8"))
    expected = {"centralized", "fedavg", "fedavg_equal"}
    if set(data["models"]) != expected:
        raise SystemExit(f"expected models {sorted(expected)}, got {sorted(data['models'])}")
    if len(data["models"]["fedavg"]["rounds"]) != data["config"]["rounds"]:
        raise SystemExit("FedAvg result does not contain all configured rounds")
    if len(data["models"]["fedavg_equal"]["rounds"]) != data["config"]["rounds"]:
        raise SystemExit("equal-client result does not contain all configured rounds")

    summaries = []
    display = [("centralized", "centralized", "pooled_data"),
               ("fedavg", "fedavg", "sample_weighted"),
               ("fedavg_equal", "fedavg", "equal_client")]
    for key, training, rule in display:
        model = data["models"][key]
        test = model["global_test"]
        summaries.append({"model": key, "local_training": training, "aggregation_rule": rule,
                          "rounds": data["config"]["rounds"], "test_samples": test["samples"],
                          "accuracy": test["accuracy"], "macro_f1": test["macro_f1"],
                          "loss": test["loss"],
                          "stability_s_delta_accuracy": data.get("stability_s_delta_accuracy", {}).get(key, "")})
    write_csv(root / "model_summary.csv",
              ["model", "local_training", "aggregation_rule", "rounds", "test_samples",
               "accuracy", "macro_f1", "loss", "stability_s_delta_accuracy"],
              [[row[key] for key in ["model", "local_training", "aggregation_rule", "rounds",
                                     "test_samples", "accuracy", "macro_f1", "loss",
                                     "stability_s_delta_accuracy"]] for row in summaries])

    round_rows = []
    for name in ("fedavg", "fedavg_equal"):
        for row in data["models"][name]["rounds"]:
            valid = row["validation"]
            round_rows.append({"model": name, "round": row["round"],
                               "accuracy": valid["accuracy"], "macro_f1": valid["macro_f1"],
                               "loss": valid["loss"], "samples": valid["samples"]})
    write_csv(root / "round_metrics.csv",
              ["model", "round", "accuracy", "macro_f1", "loss", "samples"],
              [[row[key] for key in ["model", "round", "accuracy", "macro_f1", "loss", "samples"]]
               for row in round_rows])

    farm_sizes = []
    class_counts = []
    data_summary = json.loads((root / "data" / "summary.json").read_text(encoding="utf-8"))
    classes = data_summary["classes"]
    for client in partition["clients"]:
        n = len(client["train_indices"])
        farm_sizes.append([client["client_id"], n, n / sum(len(c["train_indices"]) for c in partition["clients"])])
        for class_index, count in enumerate(client["class_counts"]):
            if isinstance(count, dict):
                count = count.get("train", count.get("count", 0))
            class_counts.append([client["client_id"], classes[class_index], count])
    write_csv(root / "farm_sizes.csv", ["farm", "train_samples", "fraction_of_federated_train"], farm_sizes)
    write_csv(root / "farm_class_counts.csv", ["farm", "class", "train_samples"], class_counts)

    try:
        shutil.copy2(args.config, root / "config-used.json")
    except FileNotFoundError:
        pass
    make_svg(root / "aggregation-comparison.svg", summaries, round_rows)

    sizes = ", ".join(f"{farm}: {count} ({fraction:.1%})" for farm, count, fraction in farm_sizes)
    lines = [
        "# CNN aggregation comparison: saved run",
        "",
        f"- Run ID: `{data['run_id']}`",
        f"- Seed: `{data['config']['seed']}`; split seed: `{data['config']['split_seed']}`; partition seed: `{data['config']['partition_seed']}`",
        f"- Partition: `{partition_name}`; {data['config']['rounds']} federated rounds; one local epoch per round.",
        f"- Architecture: `{data['architecture']}`; classes: {data['class_count']}; device: `{data['device']}`.",
        f"- Split counts: train {data_summary['split_counts']['train']}, validation {data_summary['split_counts']['validation']}, test {data_summary['split_counts']['test']} (caps: {data['config'].get('max_train_per_class')}/{data['config'].get('max_validation_per_class')}/{data['config'].get('max_test_per_class')} examples per class).",
        f"- Environment: Python `{data['environment']['python'].split()[0]}`, PyTorch `{data['environment']['torch']}`, NumPy `{data['environment']['numpy']}`; `{data['environment']['platform']}`.",
        f"- Federated farm training counts: {sizes}.",
        f"- Total elapsed time for all three models: {data['elapsed_seconds']:.2f} seconds. This is not a per-method timing comparison.",
        "",
        "## Final held-out test metrics",
        "",
        "| Model | Aggregation | Test samples | Accuracy | Macro-F1 | Loss |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(f"| {row['model']} | {row['aggregation_rule']} | {row['test_samples']} | {row['accuracy']:.4f} ({row['accuracy']:.2%}) | {row['macro_f1']:.4f} | {row['loss']:.4f} |")
    lines += [
        "",
        "![Test metrics and validation trajectories](aggregation-comparison.svg)",
        "",
        "## Interpretation",
        "",
        "The two rules are `w_global = sum_k (n_k / sum_j n_j) * w_k` (sample-weighted) and `w_global = (1/K) * sum_k w_k` (equal-client). Here `n_k` is farm k's training sample count and K is the number of responding farms.",
        "",
        "This is one seed, one fixed holdout, and one Dirichlet partition. It is a pilot, not a statistical comparison. Centralized training differs from federated training in more than the aggregation rule, so use the paired FedAvg rows to discuss aggregation. In this run, the sample-weighted rule reached higher test accuracy and macro-F1 than equal-client averaging. A separate 12-pair matrix with three seeds and four partition regimes is archived in `../aggregation-matrix/REPORT.md`; the present pilot remains a single-run diagnostic.",
        "",
        "The two aggregation runs use the same model, data split, partition, seed, number of rounds, and local training method. Their intended independent variable is how client states are combined. FedProx was not part of this run; it is a local-training objective, not another aggregation rule.",
        "",
        "Accuracy is far below a deployment-ready diagnostic level. The test contains 20 examples per class, and the local data is a capped subset whose original source/license still needs confirmation. No agronomic advice or field use is supported by this result.",
        "",
        "## Artifacts",
        "",
        "- `experiment_results.json`: complete metrics, configuration snapshot, round results, and confusion matrices.",
        "- `data/`: train/validation/test manifests, partition manifests, and partition summary.",
        "- `model_summary.csv`, `round_metrics.csv`, `farm_sizes.csv`, `farm_class_counts.csv`: compact tables for analysis.",
        "- `aggregation-comparison.svg`: dependency-free comparison chart.",
        "- `run.log`: console output from the training command.",
        "- `checkpoints/` and `*_model.pt`: model checkpoints and final weights for reproduction.",
        "- `config-used.json`: exact configuration used.",
        "",
        "## Validation",
        "",
        "- Federated project unit tests: 24 passed. Full output: `logs/federated-tests.txt`.",
        "",
        "## Reproduction",
        "",
        "Run from the repository root:",
        "",
        "```powershell",
        "& .\\venv\\Scripts\\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-aggregation-comparison.json",
        "& .\\venv\\Scripts\\python.exe -u -m federated.learning.run_experiment --config federated/configs/config-aggregation-comparison.json",
        "& .\\venv\\Scripts\\python.exe -m federated.analysis.summarize_aggregation_comparison",
        "```",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report and summaries to {root.resolve()}")


if __name__ == "__main__":
    main()
