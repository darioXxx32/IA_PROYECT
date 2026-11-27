"""Run a resumable, paired FedAvg/FedProx multi-seed partition matrix."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PARTITIONS = ("iid", "dirichlet_alpha_1.0", "dirichlet_alpha_0.5", "dominant_85_7.5")
DEFAULT_SEEDS = (20261108, 20261109, 20261110)


def build_config(base: dict, *, partition: str, seed: int, output_dir: Path,
                 mu: float, rounds: int | None = None) -> dict:
    """Return one paired-method replicate, preserving the fixed split seed."""
    config = dict(base)
    config.update({
        "seed": seed,
        "partition_seed": seed,
        "partition": partition,
        "fedprox_mu": mu,
        "fedprox_mu_values": [mu],
        "models": ["fedavg", "fedprox"],
        "output_dir": str(output_dir),
        "run_id": f"{partition}-seed-{seed}",
    })
    if rounds is not None:
        config["rounds"] = rounds
    return config


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(command)}\n{tail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path,
                        default=Path("federated/configs/config-dedup-pilot-alpha05.json"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("federated/results/repeated-seed"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--partition", choices=PARTITIONS, action="append",
                        help="restrict to selected partitions; repeat option as needed")
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--rounds", type=int, help="override rounds for a smaller pilot")
    parser.add_argument("--plan-only", action="store_true", help="write the plan without running training")
    args = parser.parse_args()

    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    if "duplicate_groups_file" not in base:
        raise SystemExit("base config must provide duplicate_groups_file for duplicate-safe splits")
    fixed_split_seed = base.get("split_seed", base["seed"])
    partitions = args.partition or list(PARTITIONS)
    jobs = []
    for partition in partitions:
        for seed in args.seeds:
            output_dir = args.output_root / partition / f"seed-{seed}"
            config = build_config(base, partition=partition, seed=seed,
                                  output_dir=output_dir, mu=args.mu, rounds=args.rounds)
            config["split_seed"] = fixed_split_seed
            config_path = args.output_root / "configs" / partition / f"seed-{seed}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            jobs.append((partition, seed, config_path, output_dir))

    plan = {
        "base_config": str(args.base_config), "fixed_split_seed": fixed_split_seed,
        "seeds": args.seeds, "partitions": partitions, "methods": ["fedavg", "fedprox"],
        "fedprox_mu": args.mu, "rounds": args.rounds or base["rounds"],
        "replicate_count": len(jobs), "paired_model_runs": 2 * len(jobs),
        "note": ("The train/validation/test split seed is fixed; training and farm partition seeds vary. "
                 "Across-seed spread is conditional on this held-out split."),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan_only:
        return

    python = sys.executable
    for index, (partition, seed, config_path, output_dir) in enumerate(jobs, start=1):
        result_path = output_dir / "experiment_results.json"
        if result_path.is_file():
            existing = json.loads(result_path.read_text(encoding="utf-8"))
            existing_config = existing.get("config", {})
            if (existing_config.get("seed") == seed
                    and existing_config.get("partition_seed") == seed
                    and existing_config.get("split_seed") == fixed_split_seed
                    and existing_config.get("partition") == partition
                    and set(existing.get("models", {})) == {"fedavg", f"fedprox_mu_{args.mu:g}"}):
                print(f"[{index}/{len(jobs)}] SKIP completed {partition} seed={seed}", flush=True)
                continue
            raise RuntimeError(f"Existing result does not match this plan: {result_path}")

        if output_dir.exists():
            resolved_root = args.output_root.resolve()
            resolved_run = output_dir.resolve()
            if resolved_root not in resolved_run.parents:
                raise RuntimeError(f"Refusing to reset output outside the matrix directory: {resolved_run}")
            # A missing summary means the previous attempt did not commit a complete
            # result. Remove only this generated run directory so stale optimizer
            # checkpoints cannot be mistaken for the beginning of a fresh replicate.
            shutil.rmtree(resolved_run)

        print(f"[{index}/{len(jobs)}] PREPARE {partition} seed={seed}", flush=True)
        run_command([python, "-m", "federated.data_prep.prepare_data", "--config", str(config_path)],
                    output_dir / "prepare.log")
        print(f"[{index}/{len(jobs)}] TRAIN paired FedAvg/FedProx {partition} seed={seed}", flush=True)
        run_command([python, "-m", "federated.learning.run_experiment", "--config", str(config_path)],
                    output_dir / "train.log")
    print("All planned replicate jobs are complete.", flush=True)


if __name__ == "__main__":
    main()
