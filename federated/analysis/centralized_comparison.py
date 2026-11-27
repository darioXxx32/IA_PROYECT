"""Validation and paired metric helpers for pooled-vs-federated runs."""
from __future__ import annotations

import hashlib
import statistics
from pathlib import Path


SPLITS = ("train", "validation", "test")


def normalize_centralized_config(base_config: dict, output_dir: Path,
                                 run_id: str) -> dict:
    config = dict(base_config)
    config.update({"output_dir": str(output_dir.resolve()),
                   "models": ["centralized"], "partition": "iid", "run_id": run_id})
    return config


def manifest_hashes(data_dir: Path) -> dict[str, str]:
    hashes = {}
    for split in SPLITS:
        path = data_dir / f"{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing {split} manifest: {path}")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def assert_manifests_match(candidate_data_dir: Path, reference_data_dir: Path) -> dict:
    candidate = manifest_hashes(candidate_data_dir)
    reference = manifest_hashes(reference_data_dir)
    differences = [f"{split}.json" for split in SPLITS
                   if candidate[split] != reference[split]]
    if differences:
        raise ValueError("centralized manifests differ from architecture matrix: "
                         + ", ".join(differences))
    return candidate


def build_three_way_rows(matrix_rows: list[dict], central_by_seed: dict[int, dict]) -> list[dict]:
    rows = []
    seen = set()
    for matrix in matrix_rows:
        seed = int(matrix["seed"])
        partition = matrix["partition"]
        key = (seed, partition)
        if key in seen:
            raise ValueError(f"duplicate architecture matrix pair for seed={seed}, partition={partition}")
        seen.add(key)
        if seed not in central_by_seed:
            raise ValueError(f"missing centralized baseline for seed {seed}")
        central = central_by_seed[seed]["global_test"]
        sample_count = int(matrix["test_samples"])
        if int(central.get("samples", -1)) != sample_count:
            raise ValueError(f"test sample count differs for seed {seed}")
        row = {"seed": seed, "partition": partition, "test_samples": sample_count}
        for method, metrics in (
            ("central", central),
            ("fixed", {"accuracy": matrix["fixed_accuracy"],
                       "macro_f1": matrix["fixed_macro_f1"]}),
            ("rotating", {"accuracy": matrix["rotating_accuracy"],
                           "macro_f1": matrix["rotating_macro_f1"]}),
        ):
            row[f"{method}_accuracy"] = float(metrics["accuracy"])
            row[f"{method}_macro_f1"] = float(metrics["macro_f1"])
        row["central_minus_fixed_accuracy"] = row["central_accuracy"] - row["fixed_accuracy"]
        row["central_minus_rotating_accuracy"] = row["central_accuracy"] - row["rotating_accuracy"]
        row["rotating_minus_fixed_accuracy"] = row["rotating_accuracy"] - row["fixed_accuracy"]
        row["central_minus_fixed_macro_f1"] = row["central_macro_f1"] - row["fixed_macro_f1"]
        row["central_minus_rotating_macro_f1"] = row["central_macro_f1"] - row["rotating_macro_f1"]
        row["rotating_minus_fixed_macro_f1"] = row["rotating_macro_f1"] - row["fixed_macro_f1"]
        rows.append(row)
    return sorted(rows, key=lambda row: (row["partition"], row["seed"]))


def build_repeated_training_rows(replicate_summary: dict,
                                 central_by_seed: dict[int, dict]) -> list[dict]:
    """Pair pooled runs with completed FedAvg/FedProx replicates by seed/partition."""
    plan = replicate_summary.get("plan", {})
    expected = {(partition, int(seed)) for partition in plan.get("partitions", [])
                for seed in plan.get("seeds", [])}
    runs = {}
    for run in replicate_summary.get("runs", []):
        key = (run.get("partition"), int(run.get("seed", -1)))
        method = run.get("method")
        if method not in {"fedavg", f"fedprox_mu_{plan.get('fedprox_mu', 0.01):g}"}:
            continue
        if (key, method) in runs:
            raise ValueError(f"duplicate replicate method row: {key}, {method}")
        runs[(key, method)] = run
    fedprox_name = f"fedprox_mu_{plan.get('fedprox_mu', 0.01):g}"
    rows = []
    for partition, seed in sorted(expected):
        if seed not in central_by_seed:
            raise ValueError(f"missing centralized baseline for seed {seed}")
        central = central_by_seed[seed].get("global_test", {})
        fedavg = runs.get(((partition, seed), "fedavg"))
        fedprox = runs.get(((partition, seed), fedprox_name))
        if fedavg is None or fedprox is None:
            raise ValueError(f"incomplete FedAvg/FedProx pair for seed={seed}, partition={partition}")
        sample_counts = {int(central.get("samples", -1)), int(fedavg.get("samples", -1)),
                         int(fedprox.get("samples", -1))}
        if len(sample_counts) != 1 or -1 in sample_counts:
            raise ValueError(f"test sample count differs for seed={seed}, partition={partition}")
        row = {"seed": seed, "partition": partition, "test_samples": sample_counts.pop()}
        for method, metrics in (("central", central), ("fedavg", fedavg), ("fedprox", fedprox)):
            row[f"{method}_accuracy"] = float(metrics["accuracy"] if method != "central"
                                               else metrics["accuracy"])
            row[f"{method}_macro_f1"] = float(metrics["macro_f1"])
        row["central_minus_fedavg_accuracy"] = row["central_accuracy"] - row["fedavg_accuracy"]
        row["central_minus_fedprox_accuracy"] = row["central_accuracy"] - row["fedprox_accuracy"]
        row["fedprox_minus_fedavg_accuracy"] = row["fedprox_accuracy"] - row["fedavg_accuracy"]
        row["central_minus_fedavg_macro_f1"] = row["central_macro_f1"] - row["fedavg_macro_f1"]
        row["central_minus_fedprox_macro_f1"] = row["central_macro_f1"] - row["fedprox_macro_f1"]
        row["fedprox_minus_fedavg_macro_f1"] = row["fedprox_macro_f1"] - row["fedavg_macro_f1"]
        rows.append(row)
    if len(runs) != len(expected) * 2:
        raise ValueError("replicate summary contains unexpected or duplicate training rows")
    return sorted(rows, key=lambda row: (row["partition"], row["seed"]))


def summarize_metric(rows: list[dict], field: str) -> dict:
    values = [float(row[field]) for row in rows]
    return {"n": len(values),
            "mean": statistics.mean(values) if values else None,
            "population_sd": statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None}


def summarize_by_partition(rows: list[dict]) -> dict:
    partitions = sorted({row["partition"] for row in rows})
    fields = [f"{method}_{metric}" for method in ("central", "fixed", "rotating")
              for metric in ("accuracy", "macro_f1")]
    fields += ["central_minus_fixed_accuracy", "central_minus_rotating_accuracy",
               "rotating_minus_fixed_accuracy", "central_minus_fixed_macro_f1",
               "central_minus_rotating_macro_f1", "rotating_minus_fixed_macro_f1"]
    return {partition: {field: summarize_metric(
                [row for row in rows if row["partition"] == partition], field)
            for field in fields}
            for partition in partitions}
