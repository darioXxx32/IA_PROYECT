"""Summarize class, farm, and round-stability metrics from saved HTTP matrix runs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

from federated.learning.metrics import round_stability


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values: list[float]) -> dict:
    return {"n": len(values), "mean": fmean(values),
            "population_sd": pstdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)}


def summarize(matrix_dir: Path) -> dict:
    with (matrix_dir / "runs.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"no matrix rows found in {matrix_dir}")

    seen: set[tuple[str, str]] = set()
    class_values: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(
        lambda: {"fixed": [], "rotating": []})
    class_support: dict[tuple[str, str, int], int] = {}
    farm_values: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"accuracy": [], "macro_f1": [], "samples": []})
    stability_values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"fixed": [], "rotating": []})
    global_values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"accuracy": [], "macro_f1": []})
    seeds_by_partition: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        partition, seed = row["partition"], row["seed"]
        key = (partition, seed)
        if key in seen:
            raise ValueError(f"duplicate matrix pair: {key}")
        seen.add(key)
        seeds_by_partition[partition].add(seed)
        comparison = read_json(Path(row["comparison_file"]))
        if not comparison.get("final_model_exact_match"):
            raise ValueError(f"fixed and rotating final models differ for {key}; cannot share farm metrics")

        fixed_result = read_json(Path(comparison["fixed_result"]))
        rotating_result = read_json(Path(comparison["rotating_result"]))
        class_summary = read_json(Path(fixed_result["config"]["output_dir"]) / "data" / "summary.json")
        class_names = class_summary["classes"]
        for method, result in (("fixed", fixed_result), ("rotating", rotating_result)):
            metrics = result["global_test"]
            if len(metrics["per_class_recall"]) != len(class_names):
                raise ValueError(f"class recall length mismatch for {key} {method}")
            for metric_name in ("accuracy", "macro_f1"):
                global_values[(partition, method)][metric_name].append(float(metrics[metric_name]))
            for index, (label, recall, support) in enumerate(zip(
                    class_names, metrics["per_class_recall"], metrics["per_class_support"])):
                ckey = (partition, label, index)
                class_values[ckey][method].append(float(recall))
                previous_support = class_support.setdefault(ckey, int(support))
                if previous_support != int(support):
                    raise ValueError(f"class support changed across seeds for {partition}/{label}")
            validation = [float(item["validation"]["accuracy"]) for item in result["rounds"]]
            stability = round_stability(validation)
            if stability is None:
                raise ValueError(f"not enough validation rounds to compute stability for {key}")
            stability_values[(partition, "S_delta_accuracy")][method].append(stability)

        # Farm test splits are shared by both paths because each pair's final
        # model tensors match exactly; use the fixed run's local test breakdown.
        for farm_id, metrics in fixed_result["per_farm_test"].items():
            for metric_name in ("accuracy", "macro_f1"):
                farm_values[(partition, farm_id, metric_name)][metric_name].append(
                    float(metrics[metric_name]))
            farm_values[(partition, farm_id, "accuracy")]["samples"].append(
                int(metrics["samples"]))
            farm_values[(partition, farm_id, "macro_f1")]["samples"].append(
                int(metrics["samples"]))

    for partition, seeds in seeds_by_partition.items():
        if len(seeds) < 2:
            raise ValueError(f"at least two seeds are required for summary: {partition}")

    partitions = sorted(seeds_by_partition)
    summary = {
        "schema_version": 1,
        "experiment_type": "architecture_extended_diagnostics",
        "source": "saved matched fixed/rotating HTTP architecture matrix",
        "matrix_dir": str(matrix_dir),
        "pair_count": len(rows),
        "partitions": partitions,
        "seeds_by_partition": {key: sorted(value) for key, value in seeds_by_partition.items()},
        "final_states_exact_for_all_pairs": True,
        "stability_definition": "population standard deviation of consecutive validation-accuracy changes",
        "global_test": {}, "round_stability": {}, "per_farm_test": {},
        "per_class_recall": {},
    }
    for partition in partitions:
        summary["global_test"][partition] = {
            method: {metric: stats(global_values[(partition, method)][metric])
                     for metric in ("accuracy", "macro_f1")}
            for method in ("fixed", "rotating")
        }
        summary["round_stability"][partition] = {
            method: stats(stability_values[(partition, "S_delta_accuracy")][method])
            for method in ("fixed", "rotating")
        }
        summary["per_farm_test"][partition] = {}
        for (farm_partition, farm_id, metric_name), record in farm_values.items():
            if farm_partition != partition:
                continue
            summary["per_farm_test"][partition].setdefault(farm_id, {
                "test_samples_per_seed": stats(record["samples"]), "metrics": {}})
            summary["per_farm_test"][partition][farm_id]["metrics"][metric_name] = stats(
                record[metric_name])

    for (partition, label, index), values in sorted(class_values.items()):
        summary["per_class_recall"].setdefault(partition, []).append({
            "class_index": index, "class_name": label,
            "test_support_per_seed": class_support[(partition, label, index)],
            "fixed": stats(values["fixed"]), "rotating": stats(values["rotating"]),
        })
    return summary


def write_outputs(matrix_dir: Path, summary: dict) -> tuple[Path, Path]:
    json_path = matrix_dir / "extended-diagnostics.json"
    csv_path = matrix_dir / "per-class-recall.csv"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "partition", "class_index", "class_name", "test_support_per_seed",
            "fixed_recall_mean", "fixed_recall_population_sd",
            "rotating_recall_mean", "rotating_recall_population_sd"])
        writer.writeheader()
        for partition, classes in summary["per_class_recall"].items():
            for row in classes:
                writer.writerow({
                    "partition": partition, "class_index": row["class_index"],
                    "class_name": row["class_name"],
                    "test_support_per_seed": row["test_support_per_seed"],
                    "fixed_recall_mean": row["fixed"]["mean"],
                    "fixed_recall_population_sd": row["fixed"]["population_sd"],
                    "rotating_recall_mean": row["rotating"]["mean"],
                    "rotating_recall_population_sd": row["rotating"]["population_sd"],
                })
    return json_path, csv_path


def append_report(matrix_dir: Path, summary: dict, json_path: Path, csv_path: Path) -> None:
    report = matrix_dir / "REPORT.md"
    content = report.read_text(encoding="utf-8")
    marker = "## Extended class, farm, and round diagnostics"
    if marker in content:
        content = content[:content.index(marker)].rstrip()
    lines = ["", marker, "",
             "The following diagnostics were calculated from the saved JSON records; no models were retrained. Values are mean +/- population SD across three seeds. Farm-local test subsets are generated from the same held-out images using the corresponding training-partition proportions; they are simulated diagnostics, not independent farm datasets.", "",
             "| Partition | S_delta fixed | S_delta rotating | Exact final states |", "|---|---:|---:|---:|"]
    for partition in summary["partitions"]:
        fixed = summary["round_stability"][partition]["fixed"]
        rotating = summary["round_stability"][partition]["rotating"]
        lines.append(f"| {partition} | {fixed['mean']:.5f} +/- {fixed['population_sd']:.5f} | {rotating['mean']:.5f} +/- {rotating['population_sd']:.5f} | 3/3 per seed pair |")
    lines.extend(["", "| Partition | Farm | Test samples/seed (range) | Accuracy mean +/- SD | Macro-F1 mean +/- SD |", "|---|---|---:|---:|---:|"])
    for partition in summary["partitions"]:
        for farm_id, farm in sorted(summary["per_farm_test"][partition].items()):
            accuracy, f1 = farm["metrics"]["accuracy"], farm["metrics"]["macro_f1"]
            sample_range = farm["test_samples_per_seed"]
            lines.append(f"| {partition} | {farm_id} | {sample_range['min']}-{sample_range['max']} | {accuracy['mean']:.4f} +/- {accuracy['population_sd']:.4f} | {f1['mean']:.4f} +/- {f1['population_sd']:.4f} |")
    lines.extend(["", f"Per-class recall for all 39 classes and three partitions is in [`{csv_path.name}`]({csv_path.name}); its source metrics and stability records are in [`{json_path.name}`]({json_path.name}). Fixed and rotating recall match for every paired run because the final model states match exactly. Each class has only eight test images per seed, so recall increments are coarse and these results are descriptive.", ""])
    report.write_text(content + "\n" + "\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path,
                        default=Path("federated/results/architecture-matrix-20261121"))
    args = parser.parse_args()
    matrix_dir = args.matrix_dir.resolve()
    summary = summarize(matrix_dir)
    json_path, csv_path = write_outputs(matrix_dir, summary)
    append_report(matrix_dir, summary, json_path, csv_path)
    print(json.dumps({"pair_count": summary["pair_count"], "partitions": summary["partitions"],
                      "per_class_rows": sum(map(len, summary["per_class_recall"].values())),
                      "report": str(matrix_dir / "REPORT.md"),
                      "diagnostics": str(json_path), "per_class_recall": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
