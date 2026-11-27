"""Run and summarize a resumable multi-seed FedProx proximal-strength sweep."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def write_comparison(root: Path, mu_values: list[float]) -> None:
    rows = []
    for mu in mu_values:
        label = f"mu-{mu:g}"
        summary_path = root / label / "replicate-summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        aggregates = {(row["partition"], row["method"]): row
                      for row in summary["aggregates"]}
        for partition in summary["plan"]["partitions"]:
            baseline = aggregates[(partition, "fedavg")]
            proximal = aggregates[(partition, f"fedprox_mu_{mu:g}")]
            rows.append({
                "mu": mu,
                "partition": partition,
                "seeds": baseline["accuracy"]["n"],
                "fedavg_accuracy_mean": baseline["accuracy"]["mean"],
                "fedavg_accuracy_sd": baseline["accuracy"]["sample_sd"],
                "fedprox_accuracy_mean": proximal["accuracy"]["mean"],
                "fedprox_accuracy_sd": proximal["accuracy"]["sample_sd"],
                "accuracy_difference_mean": (proximal["accuracy"]["mean"]
                                             - baseline["accuracy"]["mean"]),
                "fedprox_macro_f1_mean": proximal["macro_f1"]["mean"],
                "fedprox_macro_f1_sd": proximal["macro_f1"]["sample_sd"],
                "fedprox_stability_mean": proximal["s_delta_accuracy"]["mean"],
                "fedprox_stability_sd": proximal["s_delta_accuracy"]["sample_sd"],
            })

    csv_path = root / "mu-comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# FedProx proximal-strength comparison", "",
        "FedAvg is rerun alongside each FedProx value using paired seeds, partitions, and a fixed duplicate-safe holdout. ",
        "Accuracy and macro-F1 are mean +/- sample SD across seeds. The accuracy difference is FedProx minus FedAvg in percentage points. ",
        "These results are conditional on the capped dataset and fixed split; they are descriptive, not a significance test.", "",
        "| Partition | mu | Seeds | FedAvg accuracy | FedProx accuracy | Difference (pp) | FedProx macro-F1 | FedProx stability |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(mean: float | None, sd: float | None, *, percent: bool = False,
            digits: int = 3) -> str:
        if mean is None:
            return "n/a"
        scale = 100 if percent else 1
        return f"{mean * scale:.{digits}f} +/- {sd * scale:.{digits}f}"

    for row in rows:
        lines.append(
            f"| {row['partition']} | {row['mu']:g} | {row['seeds']} | "
            f"{fmt(row['fedavg_accuracy_mean'], row['fedavg_accuracy_sd'], percent=True, digits=2)}% | "
            f"{fmt(row['fedprox_accuracy_mean'], row['fedprox_accuracy_sd'], percent=True, digits=2)}% | "
            f"{row['accuracy_difference_mean'] * 100:+.2f} | "
            f"{fmt(row['fedprox_macro_f1_mean'], row['fedprox_macro_f1_sd'], digits=4)} | "
            f"{fmt(row['fedprox_stability_mean'], row['fedprox_stability_sd'], digits=5)} |"
        )
    (root / "mu-comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "mu-comparison.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Wrote {len(rows)} partition/mu rows to {root / 'mu-comparison.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path,
                        default=Path("federated/configs/config-dedup-pilot-alpha05.json"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("federated/results/mu-sweep-20round"))
    parser.add_argument("--mu-values", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261108, 20261109, 20261110])
    parser.add_argument("--partition", action="append", help="limit to a partition; may be repeated")
    parser.add_argument("--rounds", type=int, help="override the configured round count")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    plan = {"base_config": str(args.base_config), "mu_values": args.mu_values,
            "seeds": args.seeds, "partitions": args.partition or "all",
            "rounds_override": args.rounds,
            "note": "Each mu has a separate paired matrix directory; the fixed split seed is inherited from the base config."}
    (root / "sweep-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2), flush=True)

    for mu in args.mu_values:
        subroot = root / f"mu-{mu:g}"
        command = [sys.executable, "-m", "federated.experiments.run_replicates",
                   "--base-config", str(args.base_config), "--output-root", str(subroot),
                   "--mu", str(mu), "--seeds", *(str(seed) for seed in args.seeds)]
        for partition in args.partition or []:
            command.extend(["--partition", partition])
        if args.rounds is not None:
            command.extend(["--rounds", str(args.rounds)])
        if args.plan_only:
            command.append("--plan-only")
        print(f"=== FedProx mu={mu:g}: {len(args.seeds)} seeds ===", flush=True)
        subprocess.run(command, check=True)
        if not args.plan_only:
            subprocess.run([sys.executable, "-m", "federated.analysis.summarize_replicates",
                            "--root", str(subroot)], check=True)
            subprocess.run([sys.executable, "-m", "federated.analysis.plot_replicate_summary",
                            "--root", str(subroot)], check=True)

    if not args.plan_only:
        write_comparison(root, args.mu_values)


if __name__ == "__main__":
    main()
