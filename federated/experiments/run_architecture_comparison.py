"""Run matched fixed- and rotating-aggregator CNN smoke experiments."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from federated.analysis.architecture_comparison import compare_architecture_results
from federated.experiments.dropout_evidence import artifact_reference


ROOT = Path(__file__).resolve().parents[2]


def run_logged(command: list[str], logfile: Path) -> None:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {logfile}")


def latest_result(folder: Path, pattern: str) -> Path:
    candidates = list(folder.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"no result matching {pattern} in {folder}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-architecture-smoke.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/architecture-comparison"))
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    fixed_dir = output_dir / "fixed"
    rotating_dir = output_dir / "rotating"
    fixed_log = output_dir / "logs" / f"fixed-{stamp}.log"
    rotating_log = output_dir / "logs" / f"rotating-{stamp}.log"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["output_dir"] = str(output_dir / "prepared")
    config_path = output_dir / "config-used.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    run_logged([sys.executable, "-m", "federated.experiments.run_http_smoke",
                "--config", str(config_path), "--partition", args.partition,
                "--algorithm", args.algorithm,
                "--aggregation-rule", args.aggregation_rule,
                "--rounds", str(config["rounds"]), "--timeout", str(args.timeout),
                "--output-dir", str(fixed_dir)], fixed_log)
    run_logged([sys.executable, "-m", "federated.experiments.run_rotating_smoke",
                "--config", str(config_path), "--partition", args.partition,
                "--algorithm", args.algorithm,
                "--aggregation-rule", args.aggregation_rule,
                "--timeout", str(args.timeout),
                "--output-dir", str(rotating_dir)], rotating_log)

    fixed_path = latest_result(fixed_dir,
                               f"http-{args.algorithm}-{args.partition}-*.json")
    rotating_path = latest_result(rotating_dir,
                                  f"rotating-{args.algorithm}-{args.partition}-*.json")
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    rotating = json.loads(rotating_path.read_text(encoding="utf-8"))
    fixed_model = fixed_dir / f"http-{args.algorithm}-{fixed['run_id']}.pt"
    rotating_model = rotating_dir / f"rotating-{args.algorithm}-{rotating['run_id']}.pt"
    fixed_weights = torch.load(fixed_model,
                               map_location="cpu", weights_only=True)
    rotating_weights = torch.load(rotating_model,
                                  map_location="cpu", weights_only=True)
    comparison = compare_architecture_results(fixed, rotating,
                                              fixed_weights, rotating_weights)
    comparison.update({
        key: artifact_reference(path, ROOT)
        for key, path in (("fixed_result", fixed_path), ("rotating_result", rotating_path),
                          ("fixed_model", fixed_model), ("rotating_model", rotating_model))
    })
    comparison_path = output_dir / f"comparison-{fixed['run_id']}-{rotating['run_id']}.json"
    comparison_path.write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "architecture", "partition", "algorithm", "aggregation_rule", "rounds",
            "test_samples", "fixed_accuracy", "rotating_accuracy",
            "accuracy_delta_rotating_minus_fixed", "fixed_macro_f1", "rotating_macro_f1",
            "macro_f1_delta_rotating_minus_fixed", "fixed_http_entity_body_bytes",
            "rotating_peer_http_entity_body_bytes", "fixed_elapsed_seconds",
            "rotating_elapsed_seconds", "final_model_max_abs_difference",
            "final_model_exact_match"])
        writer.writeheader()
        writer.writerow({key: comparison[key] for key in writer.fieldnames})

    report = [
        "# Fixed versus rotating aggregator: matched CNN smoke comparison", "",
        f"- Fixed coordinator run: `{fixed['run_id']}`.",
        f"- Rotating aggregator run: `{rotating['run_id']}`.",
        f"- Matched setup: {comparison['architecture']}, `{comparison['partition']}`, "
        f"{comparison['algorithm']}, {comparison['aggregation_rule']}, "
        f"{comparison['rounds']} rounds, {comparison['test_samples']} held-out samples.",
        f"- Rotating leaders: {' -> '.join(comparison['rotating_round_leaders'])}.",
        f"- Final tensor states exactly equal: **{comparison['final_model_exact_match']}** "
        f"(maximum absolute difference {comparison['final_model_max_abs_difference']:.3g}).", "",
        "| Measure | Fixed HTTP coordinator | Rotating HTTP aggregator | Rotating minus fixed |",
        "|---|---:|---:|---:|",
        f"| Test accuracy | {comparison['fixed_accuracy']:.4f} | {comparison['rotating_accuracy']:.4f} | {comparison['accuracy_delta_rotating_minus_fixed']:+.4f} |",
        f"| Test macro-F1 | {comparison['fixed_macro_f1']:.4f} | {comparison['rotating_macro_f1']:.4f} | {comparison['macro_f1_delta_rotating_minus_fixed']:+.4f} |",
        f"| HTTP entity-body bytes | {comparison['fixed_http_entity_body_bytes']:,} | {comparison['rotating_peer_http_entity_body_bytes']:,} | {comparison['rotating_peer_http_entity_body_bytes'] - comparison['fixed_http_entity_body_bytes']:+,} |",
        f"| Elapsed seconds | {comparison['fixed_elapsed_seconds']:.2f} | {comparison['rotating_elapsed_seconds']:.2f} | {comparison['rotating_elapsed_seconds'] - comparison['fixed_elapsed_seconds']:+.2f} |", "",
        "## Interpretation", "",
        "Both runs use the same initial seed, fixed split, farm partition, CNN, local training settings, aggregation rule, and round budget. The fixed-coordinator path sends fit instructions/results between one coordinator and the farms. In the rotating path, the elected farm aggregates locally, commits the version to peers, and hands the next round/model directly to the next elected farm. The one-time launcher initializes round 1 and retrieves artifacts; it does not drive later rounds.", "",
        "These measurements are a localhost process-level protocol comparison. HTTP byte totals count entity bodies and exclude HTTP headers and TCP/IP framing; rotating totals also exclude the one-time launcher bootstrap, event collection, and final artifact download. Fixed and rotating paths count different network roles, so byte totals describe this declared accounting boundary, not total production-network cost. The timing is one run per architecture and is not a robust latency benchmark.", "",
        "Accuracy and macro-F1 check that both paths evaluate the same class-capped task. The result applies to this process-level smoke run. The final project report documents the paired architecture matrix, worker-dropout experiment, and Raspberry Pi trial over RabbitMQ.", "",
        "## Artifacts", "",
        "- Fixed run report: [`fixed/REPORT.md`](fixed/REPORT.md).",
        "- Rotating run report: [`rotating/REPORT.md`](rotating/REPORT.md).",
        f"- Comparison JSON: `{comparison_path.name}`.",
        f"- Comparison CSV: `{csv_path.name}`.",
        f"- Launcher logs: `logs/{fixed_log.name}` and `logs/{rotating_log.name}`.", "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Comparison report: {output_dir / 'REPORT.md'}", flush=True)
    print(f"Comparison JSON: {comparison_path}", flush=True)


if __name__ == "__main__":
    main()
