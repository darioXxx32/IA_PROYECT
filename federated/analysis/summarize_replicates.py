"""Summarize paired multi-seed FedAvg/FedProx outputs without pooling test rows."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values)}


def entropy(probabilities: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def partition_diagnostics(path: Path, class_names: list[str]) -> dict:
    """Quantify client label skew from the prepared training partition."""
    partition = json.loads(path.read_text(encoding="utf-8"))
    distributions = []
    sample_counts = []
    for client in partition["clients"]:
        counts = [client["class_counts"].get(name, 0) for name in class_names]
        total = sum(counts)
        sample_counts.append(total)
        distributions.append([count / total for count in counts] if total else [0.0] * len(class_names))
    divergences = []
    for left in range(len(distributions)):
        for right in range(left + 1, len(distributions)):
            p, q = distributions[left], distributions[right]
            middle = [(a + b) / 2 for a, b in zip(p, q)]
            divergence = entropy(middle) - (entropy(p) + entropy(q)) / 2
            divergences.append(max(0.0, divergence))
    normalized_entropies = [entropy(p) / math.log2(len(class_names))
                            for p in distributions if sum(p) > 0]
    return {"sample_counts": sample_counts,
            "mean_pairwise_jensen_shannon_bits": statistics.mean(divergences) if divergences else 0.0,
            "mean_normalized_client_entropy": statistics.mean(normalized_entropies)
            if normalized_entropies else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("federated/results/repeated-seed"))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="summarize available completed runs without claiming full coverage")
    args = parser.parse_args()
    plan_path = args.root / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rows = []
    class_names = None
    partition_rows = []
    expected = {(partition, seed) for partition in plan["partitions"] for seed in plan["seeds"]}
    seen = set()
    for partition, seed in sorted(expected):
        path = args.root / partition / f"seed-{seed}" / "experiment_results.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        data_summary = json.loads((path.parent / "data" / "summary.json").read_text(encoding="utf-8"))
        if class_names is None:
            class_names = data_summary["classes"]
        elif class_names != data_summary["classes"]:
            raise ValueError(f"Class order differs from the fixed experiment split: {path}")
        partition_rows.append({"partition": partition, "seed": seed,
                               **partition_diagnostics(path.parent / "data" / f"partition-{partition}.json",
                                                       data_summary["classes"])})
        config = result["config"]
        if (config.get("partition") != partition or config.get("seed") != seed
                or config.get("partition_seed") != seed
                or config.get("split_seed") != plan["fixed_split_seed"]):
            raise ValueError(f"Run metadata does not match the matrix plan: {path}")
        expected_methods = {"fedavg", f"fedprox_mu_{plan['fedprox_mu']:g}"}
        if set(result["models"]) != expected_methods:
            raise ValueError(f"Expected paired methods {expected_methods} in {path}")
        seen.add((partition, seed))
        for method, metrics in result["models"].items():
            rows.append({"partition": partition, "seed": seed, "method": method,
                         "accuracy": metrics["global_test"]["accuracy"],
                         "macro_f1": metrics["global_test"]["macro_f1"],
                         "s_delta_accuracy": result["stability_s_delta_accuracy"].get(method),
                         "rounds": len(metrics["rounds"]),
                         "samples": metrics["global_test"]["samples"],
                         "per_class_recall": metrics["global_test"]["per_class_recall"],
                         "per_class_support": metrics["global_test"]["per_class_support"],
                         "per_farm_test": metrics.get("per_farm_test", {})})

    missing = sorted(expected - seen)
    if missing and not args.allow_incomplete:
        preview = ", ".join(f"{p}/seed-{s}" for p, s in missing[:8])
        raise SystemExit(f"Matrix is incomplete ({len(missing)}/{len(expected)} missing): {preview}")

    grouped = defaultdict(list)
    paired = defaultdict(dict)
    for row in rows:
        grouped[(row["partition"], row["method"])].append(row)
        paired[(row["partition"], row["seed"])][row["method"]] = row
    aggregates = []
    for (partition, method), group in sorted(grouped.items()):
        aggregate = {"partition": partition, "method": method,
                     "accuracy": mean_sd([r["accuracy"] for r in group]),
                     "macro_f1": mean_sd([r["macro_f1"] for r in group]),
                     "s_delta_accuracy": mean_sd([r["s_delta_accuracy"] for r in group
                                                   if r["s_delta_accuracy"] is not None]),
                     "per_class_recall_mean": [statistics.mean(r["per_class_recall"][i] for r in group)
                                                for i in range(len(group[0]["per_class_recall"]))],
                     "per_class_recall_sample_sd": [statistics.stdev(r["per_class_recall"][i] for r in group)
                                                     if len(group) > 1 else 0.0
                                                     for i in range(len(group[0]["per_class_recall"]))],
                     "per_class_support_mean": [statistics.mean(r["per_class_support"][i] for r in group)
                                                for i in range(len(group[0]["per_class_support"]))]}
        aggregates.append(aggregate)

    paired_differences = []
    for (partition, seed), methods in sorted(paired.items()):
        if "fedavg" not in methods:
            continue
        fedprox_name = f"fedprox_mu_{plan['fedprox_mu']:g}"
        if fedprox_name not in methods:
            continue
        paired_differences.append({
            "partition": partition, "seed": seed,
            "fedprox_minus_fedavg_accuracy": methods[fedprox_name]["accuracy"] - methods["fedavg"]["accuracy"],
            "fedprox_minus_fedavg_macro_f1": methods[fedprox_name]["macro_f1"] - methods["fedavg"]["macro_f1"],
        })

    farm_groups = defaultdict(list)
    for row in rows:
        for farm_id, metrics in row["per_farm_test"].items():
            farm_groups[(row["partition"], row["method"], farm_id)].append(metrics)
    farm_aggregates = [{"partition": partition, "method": method, "farm": farm_id,
                        "accuracy": mean_sd([m["accuracy"] for m in group]),
                        "macro_f1": mean_sd([m["macro_f1"] for m in group]),
                        "samples_mean": statistics.mean(m["samples"] for m in group)}
                       for (partition, method, farm_id), group in sorted(farm_groups.items())]

    json_path = args.root / "replicate-summary.json"
    json_path.write_text(json.dumps({"plan": plan, "class_names": class_names,
                                     "completed_replicates": len(seen),
                                     "expected_replicates": len(expected), "missing": missing,
                                     "runs": rows, "aggregates": aggregates,
                                     "paired_differences": paired_differences,
                                     "per_farm_aggregates": farm_aggregates,
                                     "partition_diagnostics": partition_rows}, indent=2) + "\n",
                          encoding="utf-8")
    recall_path = args.root / "per-class-recall.csv"
    with recall_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["partition", "method", "class_index", "class_name",
                         "mean_recall_across_seeds", "sample_sd_recall_across_seeds",
                         "mean_test_support"])
        for aggregate in aggregates:
            for index, (recall, recall_sd, support) in enumerate(zip(
                    aggregate["per_class_recall_mean"], aggregate["per_class_recall_sample_sd"],
                    aggregate["per_class_support_mean"])):
                writer.writerow([aggregate["partition"], aggregate["method"], index,
                                 class_names[index], f"{recall:.8f}", f"{recall_sd:.8f}",
                                 f"{support:.2f}"])
    lines = ["# Repeated-seed experiment summary", "",
             f"Completed {len(seen)} of {len(expected)} planned partition/seed replicates. ",
             f"The split seed is fixed at `{plan['fixed_split_seed']}`; the farm partition and model seed vary. ",
             f"Each replicate pairs FedAvg with FedProx (`mu={plan['fedprox_mu']}`), "
             f"using {plan['rounds']} rounds and the same held-out examples.", "",
             "Values are mean +/- sample standard deviation across completed seeds; these are descriptive "
             "summaries, not a significance test. Since the held-out split is fixed, spread is conditional on "
             "that split and does not measure test-sample or external-farm variation.", "",
             "## Per-seed paired runs", "",
             "| Partition | Seed | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy | Rounds |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for row in rows:
        stability = "n/a" if row["s_delta_accuracy"] is None else f"{row['s_delta_accuracy']:.5f}"
        lines.append(f"| {row['partition']} | {row['seed']} | {row['method']} | {row['accuracy']:.2%} | "
                     f"{row['macro_f1']:.4f} | {stability} | {row['rounds']} |")
    lines += ["", "## Summary across seeds", "",
              "| Partition | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy |",
              "|---|---|---:|---:|---:|"]
    def fmt(item: dict, percent: bool = False, digits: int = 2) -> str:
        if item["mean"] is None:
            return "n/a"
        scale = 100 if percent else 1
        suffix = "%" if percent else ""
        pattern = f".{digits}f"
        sd = "n/a" if item["sample_sd"] is None else format(item["sample_sd"] * scale, pattern) + suffix
        return format(item["mean"] * scale, pattern) + suffix + " +/- " + sd
    for row in aggregates:
        lines.append(f"| {row['partition']} | {row['method']} | {fmt(row['accuracy'], True)} | "
                     f"{fmt(row['macro_f1'], digits=4)} | {fmt(row['s_delta_accuracy'], digits=5)} |")
    lines += ["", "## Paired method differences", "",
              f"FedProx (`mu={plan['fedprox_mu']}`) minus FedAvg, paired by partition and seed.", "",
              "| Partition | Seeds | Accuracy difference | Macro-F1 difference |",
              "|---|---:|---:|---:|"]
    for partition in plan["partitions"]:
        values = [r for r in paired_differences if r["partition"] == partition]
        if values:
            acc = mean_sd([r["fedprox_minus_fedavg_accuracy"] for r in values])
            f1 = mean_sd([r["fedprox_minus_fedavg_macro_f1"] for r in values])
            lines.append(f"| {partition} | {len(values)} | {fmt(acc, True)} | {fmt(f1, digits=4)} |")
    lines += ["", "## Per-farm held-out metrics", "",
              "Farm test subsets follow each partition's training-label allocation; interpret these as local-slice "
              "diagnostics, not as a shared test distribution.", "",
              "| Partition | Method | Farm | Accuracy | Macro-F1 | Mean test samples |",
              "|---|---|---|---:|---:|---:|"]
    for row in farm_aggregates:
        lines.append(f"| {row['partition']} | {row['method']} | {row['farm']} | "
                     f"{fmt(row['accuracy'], True)} | {fmt(row['macro_f1'], digits=4)} | {row['samples_mean']:.1f} |")
    lines += ["", "## Partition validity diagnostics", "",
              "Mean pairwise Jensen-Shannon divergence is in bits (0 means identical class distributions). "
              "Normalized entropy is 1 for a uniform client label distribution and lower as labels concentrate.", "",
              "| Partition | Seed | Farm train sizes | Mean pairwise JSD (bits) | Mean normalized client entropy |",
              "|---|---:|---|---:|---:|"]
    for row in partition_rows:
        sizes = ", ".join(str(size) for size in row["sample_counts"])
        lines.append(f"| {row['partition']} | {row['seed']} | {sizes} | "
                     f"{row['mean_pairwise_jensen_shannon_bits']:.4f} | "
                     f"{row['mean_normalized_client_entropy']:.4f} |")
    md_path = args.root / "replicate-summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} method rows for {len(seen)}/{len(expected)} replicates to "
          f"{md_path}, {json_path}, and {recall_path}")


if __name__ == "__main__":
    main()
