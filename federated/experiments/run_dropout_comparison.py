"""Run a matched fail-stop test against fixed and rotating HTTP architectures."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from federated.experiments.dropout_evidence import artifact_reference, render_dropout_report, validate_dropout_pair


ROOT = Path(__file__).resolve().parents[2]


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def latest_artifact(directory: Path, prefix: str) -> tuple[Path, dict]:
    candidates = sorted(directory.glob(f"dropout-{prefix}-*.json"),
                        key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"no {prefix} dropout artifact in {directory}")
    path = candidates[-1]
    return path, json.loads(path.read_text(encoding="utf-8"))


def run_child(command: list[str], logfile: Path) -> None:
    with logfile.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=ROOT, stdout=output,
                                stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"child process failed ({result.returncode}); inspect {logfile}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-architecture-smoke.json"))
    parser.add_argument("--partition", default="dirichlet_alpha_0.5")
    parser.add_argument("--algorithm", choices=("fedavg", "fedprox"), default="fedavg")
    parser.add_argument("--aggregation-rule", choices=("sample_weighted", "equal_client"),
                        default="sample_weighted")
    parser.add_argument("--drop-farm", default="farm-3")
    parser.add_argument("--drop-on-round", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("federated/results/dropout-comparison-20261121"))
    args = parser.parse_args()
    if args.drop_on_round <= 0 or args.timeout <= 0:
        parser.error("dropout round and timeout must be positive")
    config_path = resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.drop_on_round > config["rounds"]:
        parser.error("dropout round cannot exceed configured rounds")
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config["output_dir"] = str(output_dir / "prepared")
    config_path = output_dir / "config-used.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_dir = output_dir / "driver-logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    common = ["--config", str(config_path), "--partition", args.partition,
              "--algorithm", args.algorithm, "--aggregation-rule", args.aggregation_rule,
              "--drop-farm", args.drop_farm, "--drop-on-round", str(args.drop_on_round),
              "--timeout", str(args.timeout)]
    fixed_dir = output_dir / "fixed"
    rotating_dir = output_dir / "rotating"
    fixed_dir.mkdir(parents=True, exist_ok=True)
    rotating_dir.mkdir(parents=True, exist_ok=True)
    run_child([sys.executable, "-m", "federated.experiments.run_http_smoke", *common,
               "--output-dir", str(fixed_dir)], log_dir / "fixed-launcher.log")
    run_child([sys.executable, "-m", "federated.experiments.run_rotating_smoke", *common,
               "--output-dir", str(rotating_dir)], log_dir / "rotating-launcher.log")
    fixed_path, fixed = latest_artifact(fixed_dir, "fixed")
    rotating_path, rotating = latest_artifact(rotating_dir, "rotating")
    validation = validate_dropout_pair(fixed, rotating)
    if not validation["matched"]:
        raise RuntimeError(f"fixed and rotating outcomes do not match: {validation['checks']}")
    if (fixed["failed_round"] != args.drop_on_round
            or fixed["dropout"]["farm_id"] != args.drop_farm
            or fixed["last_committed_model_version"] != args.drop_on_round - 1):
        raise RuntimeError("runs did not preserve the expected pre-failure model version")
    combined = {
        "schema_version": 1, "experiment_type": "matched_worker_dropout_comparison",
        "status": "validated", "partition": args.partition,
        "algorithm": args.algorithm, "aggregation_rule": args.aggregation_rule,
        "dropout": {"farm_id": args.drop_farm, "round": args.drop_on_round},
        "validation": validation,
        "architectures": {"fixed": fixed, "rotating": rotating},
        "source_artifacts": {"fixed": artifact_reference(fixed_path, ROOT),
                             "rotating": artifact_reference(rotating_path, ROOT)},
        "driver_logs": artifact_reference(log_dir, ROOT),
    }
    summary_path = output_dir / "dropout-comparison-latest.json"
    summary_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    report = render_dropout_report([fixed, rotating])
    report += ("\n## Reproduction artifacts\n\n"
               f"- [Fixed run JSON]({fixed_path.relative_to(output_dir).as_posix()})\n"
               f"- [Rotating run JSON]({rotating_path.relative_to(output_dir).as_posix()})\n"
               f"- [Launcher logs]({log_dir.relative_to(output_dir).as_posix()}/)\n"
               f"- [Combined JSON]({summary_path.name})\n")
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Matched dropout comparison saved: {summary_path}", flush=True)
    print(f"Report: {output_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
