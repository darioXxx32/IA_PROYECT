"""Serve the local HTML dashboard and read-only experiment-artifact API."""
from __future__ import annotations

import argparse
import gzip
from functools import lru_cache
import json
import os
import socket
from collections import Counter
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from federated.monitoring.live_status import process_is_fresh
from federated.monitoring.http_status import read_http_snapshot
from federated.experiments.catalog import collect_experiments


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
WEB_ROOT = Path(__file__).resolve().parent / "dashboard_web"
OPERATION_ROOT = PROJECT_ROOT / "servidor" / "operacion"
ARTIFACT_SCAN_PRUNED_DIRS = {
    "data", "prepared", "checkpoints", "worker-checkpoints", "global-checkpoints",
    "node-events", "process-logs", "legacy-process-artifacts", "plots", "figures",
    "__pycache__", "experiment-catalog",
}


@lru_cache(maxsize=4096)
def _read_json_cached(path_string: str, modified_ns: int, file_size: int):
    try:
        return json.loads(Path(path_string).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_json(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return _read_json_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def http_catalog_folders(results_root: Path):
    catalog = results_root / "experiment-catalog"
    yield from catalog.glob("topology-*")
    yield from catalog.glob("dropout-*")


def discover_run_artifacts(results_root: Path) -> list[Path]:
    """Find dashboard run JSONs with one pruned traversal of the result tree."""
    found = []
    pi_exports = results_root / "raspberry-pi-lan"
    exported = []
    for directory, child_dirs, filenames in os.walk(results_root):
        child_dirs[:] = [name for name in child_dirs if name not in ARTIFACT_SCAN_PRUNED_DIRS]
        folder = Path(directory)
        for name in filenames:
            if name == "result.json" and folder.is_relative_to(pi_exports):
                exported.append(folder / name)
                continue
            if (name == "experiment_results.json"
                    or (name.endswith(".json") and name.startswith(("fedavg-", "fedprox-",
                                                                       "http-fed", "rotating-fed",
                                                                       "dropout-comparison-",
                                                                       "centralized-comparison-",
                                                                       "centralized-replicate-comparison-",
                                                                       "expanded-budget-pilot-",
                                                                       "gossip-ring-results")))):
                found.append(folder / name)
    for folder in http_catalog_folders(results_root):
        found.extend((folder / "fixed").glob("http-fed*.json"))
        found.extend((folder / "rotating").glob("rotating-fed*.json"))
        found.extend(folder.glob("dropout-comparison-latest.json"))
    for experiment in ("training", "aggregation"):
        found.extend((results_root / "experiment-catalog").glob(f"{experiment}-*/fed*/fed*.json"))
    return sorted(found) + sorted(exported)


def find_run_root(path: Path, results_root: Path) -> Path:
    parent = path.parent
    while parent == results_root or results_root in parent.parents:
        if (parent / "data" / "summary.json").is_file():
            return parent
        if parent == results_root:
            break
        parent = parent.parent
    return path.parent


def sample_weighted_reference(results_root: Path, run_root: Path, rule: str | None,
                              partition: str) -> list[dict]:
    if rule != "equal_client" or not run_root.name.startswith("aggregation-"):
        return []
    if run_root.resolve().parent != (results_root / "experiment-catalog").resolve():
        return []
    record = read_json(run_root / "manual-models.json") or {}
    weighted = record.get("models", {}).get("fedavg", {})
    if weighted.get("aggregation_rule") != "sample_weighted" or weighted.get("partition") != partition:
        return []
    return [{"round": row["round"], "validation": row["validation"]}
            for row in weighted.get("rounds", []) if isinstance(row.get("validation"), dict)]


def read_partition(root: Path, partition_name: str,
                   data_dir: Path | None = None) -> tuple[list[dict], dict]:
    data_dir = data_dir or root / "data"
    summary = read_json(data_dir / "summary.json") or {}
    partition = read_json(data_dir / f"partition-{partition_name}.json") or {}
    train_rows = read_json(data_dir / "train.json") or []
    labels = summary.get("classes", [])
    farms = []
    for client in partition.get("clients", []):
        indices = client.get("train_indices", [])
        counts = Counter()
        for index in indices:
            if isinstance(index, int) and 0 <= index < len(train_rows):
                row = train_rows[index]
                counts[row.get("class_name", str(row.get("label", "unknown")))] += 1
        farms.append({
            "id": client.get("client_id", "Farm"),
            "samples": len(indices),
            "representedClasses": len(counts),
            "classCounts": dict(counts),
        })
    return farms, summary


def find_config(run_root: Path) -> dict:
    candidates = sorted((PACKAGE_ROOT / "configs").glob("config*.json"))
    candidates.extend(sorted(OPERATION_ROOT.glob("config-*.json")))
    for config_path in candidates:
        config = read_json(config_path)
        if not config or not config.get("output_dir"):
            continue
        configured_root = (PROJECT_ROOT / config["output_dir"]).resolve()
        if configured_root == run_root.resolve():
            return config
    return {}


def checkpoint_inventory(run_root: Path) -> dict:
    checkpoint_root = run_root / "checkpoints"
    files = list(checkpoint_root.rglob("*.ckpt")) if checkpoint_root.exists() else []
    return {
        "count": len(files),
        "bytes": sum(file.stat().st_size for file in files),
        "latest": max((file.stat().st_mtime for file in files), default=None),
    }


def duplicate_split_status(run_root: Path, results_root: Path) -> dict:
    audit = (read_json(results_root / "dataset_audit_full.json") or
             read_json(results_root / "dataset_audit.json") or {})
    duplicate_groups = audit.get("exact_duplicate_groups", [])
    data_dir = run_root / "data"
    manifest_summary = read_json(data_dir / "summary.json") or {}
    split_sets = []
    for split in ("train", "validation", "test"):
        rows = read_json(data_dir / f"{split}.json")
        if not isinstance(rows, list):
            return {"groupsInDataset": len(duplicate_groups),
                    "groupsAcrossSplits": None,
                    "groupedBeforeSplit": bool(manifest_summary.get("duplicate_groups_considered"))}
        split_sets.append({row.get("path") for row in rows})
    crossing = sum(1 for group in duplicate_groups
                   if sum(bool(set(group) & paths) for paths in split_sets) > 1)
    return {"groupsInDataset": len(duplicate_groups),
            "groupsAcrossSplits": crossing,
            "groupedBeforeSplit": bool(manifest_summary.get("duplicate_groups_considered"))}


def saved_worker_events(run_root: Path, limit: int = 16) -> list[dict]:
    log_dir = run_root / "logs"
    events = []
    if not log_dir.is_dir():
        return events
    for file in sorted(log_dir.glob("*.stdout.log")):
        try:
            lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if line.strip():
                events.append({"farm": file.name.split(".")[0], "message": line.strip()})
    return events[-limit:]


def model_state_bytes(run: dict, run_root: Path, source: Path) -> int | None:
    if run.get("type") == "rabbitmq":
        candidates = [source.parent / f"{run.get('algorithm')}-{run.get('runId')}.pt"]
    else:
        names = list(run.get("models", {}))
        selected = "fedavg" if "fedavg" in names else (names[0] if names else None)
        candidates = [run_root / f"{selected}_model.pt"] if selected else []
    existing = next((candidate for candidate in candidates if candidate.is_file()), None)
    return existing.stat().st_size if existing else None


def build_experiment_run(path: Path, data: dict, results_root: Path) -> dict:
    run_root = find_run_root(path, results_root)
    config = data.get("config", {})
    partition_name = config.get("partition", "iid")
    farm_cards, split_summary = read_partition(run_root, partition_name)
    models = data.get("models", {})
    series = []
    for name, result in models.items():
        rounds = result.get("rounds", [])
        points = []
        for row in rounds:
            validation = row.get("validation", {})
            points.append({"round": row.get("round"),
                           "accuracy": validation.get("accuracy"),
                           "loss": validation.get("loss")})
        series.append({"name": name, "metric": "validation accuracy", "points": points})

    fedavg = models.get("fedavg", {})
    farm_test = fedavg.get("per_farm_test", {})
    last_round = max((len(item.get("rounds", [])) for item in models.values()), default=0)
    for farm in farm_cards:
        farm["status"] = "Participated in the last round" if last_round else "No rounds recorded"
        farm["test"] = farm_test.get(farm["id"])
        farm["losses"] = []
        for row in fedavg.get("rounds", []):
            for local in row.get("client_training", []):
                if local.get("client_id") == farm["id"]:
                    farm["losses"].append({"round": row.get("round"), "loss": local.get("loss")})

    model_rows = []
    for name, result in models.items():
        test = result.get("global_test", {})
        model_rows.append({"name": name, "accuracy": test.get("accuracy"),
                           "macroF1": test.get("macro_f1"), "samples": test.get("samples")})
    default_model = models.get("fedavg") or next(iter(models.values()), {})
    run = {
        "id": str(path.relative_to(results_root).with_suffix("")),
        "type": "experiment",
        "runId": data.get("run_id"),
        "label": f"{run_root.name} · {partition_name}",
        "source": str(path.relative_to(results_root)),
        "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "partition": partition_name,
        "architecture": data.get("architecture", config.get("architecture", "leaf_cnn")),
        "roundCount": last_round,
        "test": default_model.get("global_test", {}),
        "models": model_rows,
        "series": series,
        "rounds": [],
        "farms": farm_cards,
        "classCounts": Counter(row.get("class_name", "unknown") for row in
                                (read_json(run_root / "data" / "train.json") or [])),
        "splitCounts": split_summary.get("split_counts", {}),
        "config": config,
        "stability": data.get("stability_s_delta_accuracy", {}),
        "payloadBytes": None,
        "elapsedSeconds": data.get("elapsed_seconds"),
        "locality": "Saved results · sequential training",
        "events": [],
        "checkpoints": checkpoint_inventory(run_root),
        "modelBytes": model_state_bytes({"type": "experiment", "models": models}, run_root, path),
        "duplicateStatus": duplicate_split_status(run_root, results_root),
    }
    # Counter is serialized as a regular dictionary by the JSON response.
    run["classCounts"] = dict(run["classCounts"])
    return run


def build_rabbitmq_run(path: Path, data: dict, results_root: Path) -> dict:
    run_root = find_run_root(path, results_root)
    pi_lan = any(part.startswith("pi-lan-") or part == "raspberry-pi-lan" for part in path.parts)
    partition_name = data.get("partition", "iid")
    configured_data_dir = data.get("data_dir")
    data_dir = Path(configured_data_dir.replace("\\", "/")) if configured_data_dir else run_root / "data"
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    legacy_root = PROJECT_ROOT / "demo"
    if not data_dir.is_dir() and data_dir.is_relative_to(legacy_root):
        data_dir = OPERATION_ROOT / data_dir.relative_to(legacy_root)
    if pi_lan and not data_dir.is_dir():
        data_dir = OPERATION_ROOT / "results" / "rabbitmq" / "data"
    farms, split_summary = read_partition(run_root, partition_name, data_dir)
    rounds = data.get("rounds", [])
    responders = rounds[-1].get("participants", []) if rounds else []
    farm_summaries = data.get("farm_summaries", {})
    per_farm_losses: dict[str, list[dict]] = {farm["id"]: [] for farm in farms}
    for row in rounds:
        for farm, loss in row.get("accepted_client_losses", {}).items():
            per_farm_losses.setdefault(farm, []).append({"round": row.get("round"), "loss": loss})
    for farm in farms:
        farm["status"] = "Responded in the last round" if farm["id"] in responders else "No reply in the last round"
        farm["losses"] = per_farm_losses.get(farm["id"], [])
        farm["test"] = farm_summaries.get(farm["id"], {}).get("global_model_test_slice")
    round_series = [{"name": farm, "metric": "local training loss", "points": points}
                    for farm, points in per_farm_losses.items() if points]
    global_classes = Counter()
    for farm in farms:
        global_classes.update(farm.get("classCounts", {}))
    config = data.get("config") or find_config(run_root)
    model_path = path.with_suffix(".pt")
    if not model_path.is_file():
        model_path = path.parent / f"{data.get('algorithm')}-{data.get('run_id')}.pt"
    return {
        "id": str(path.relative_to(results_root).with_suffix("")),
        "type": "rabbitmq",
        "label": data.get("run_name") or f"{run_root.name} · {data.get('algorithm')} · {data.get('run_id')}",
        "runName": data.get("run_name"),
        "passNumber": data.get("pass_number"),
        "runId": data.get("run_id"),
        "source": str(path.relative_to(results_root)),
        "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "partition": partition_name,
        "algorithm": data.get("algorithm"),
        "aggregationRule": data.get("aggregation_rule"),
        "architecture": data.get("architecture", "leaf_cnn"),
        "roundCount": len(rounds),
        "test": data.get("global_test", {}),
        "models": [{"name": data.get("algorithm", "model"),
                    "accuracy": data.get("global_test", {}).get("accuracy"),
                    "macroF1": data.get("global_test", {}).get("macro_f1"),
                    "samples": data.get("global_test", {}).get("samples")}],
        "series": round_series,
        "rounds": rounds,
        "referenceRounds": sample_weighted_reference(results_root, run_root, data.get("aggregation_rule"), partition_name),
        "farms": farms,
        "classCounts": dict(global_classes),
        "splitCounts": split_summary.get("split_counts", {}),
        "config": config,
        "stability": {},
        "payloadBytes": data.get("communication_payload_bytes"),
        "elapsedSeconds": None,
        "locality": ("Saved Wi-Fi run · Raspberry Pi coordinator and Windows farm processes" if pi_lan
                     else "Saved results · worker processes on one computer"),
        "events": saved_worker_events(run_root),
        "checkpoints": checkpoint_inventory(run_root),
        "modelBytes": model_path.stat().st_size if model_path.is_file() else None,
        "duplicateStatus": duplicate_split_status(run_root, results_root),
    }


def build_http_architecture_run(path: Path, data: dict, results_root: Path) -> dict:
    """Adapt saved fixed/rotating HTTP CNN runs to the dashboard run schema."""
    config = data.get("config") or {}
    partition_name = data.get("partition", config.get("partition", "iid"))
    configured_root = Path(config.get("output_dir", "")) if config.get("output_dir") else None
    if configured_root and not configured_root.is_absolute():
        configured_root = PROJECT_ROOT / configured_root
    data_dir = configured_root / "data" if configured_root else None
    farms, split_summary = read_partition(path.parent, partition_name, data_dir)
    if not farms:
        farms = [{"id": farm_id, "samples": 0, "representedClasses": 0,
                  "classCounts": {}} for farm_id in data.get("farms", [])]

    rounds = data.get("rounds", [])
    algorithm = data.get("algorithm", "fedavg")
    rotating = data.get("transport") == "direct_http_rotating_aggregator" or "aggregator_id" in (rounds[0] if rounds else {})
    coordination = "Rotating HTTP aggregator" if rotating else "Fixed HTTP coordinator"
    series = [{"name": "Validation accuracy", "metric": "validation accuracy",
               "points": [{"round": row.get("round"),
                           "accuracy": row.get("validation", {}).get("accuracy"),
                           "loss": row.get("validation", {}).get("loss")}
                          for row in rounds if isinstance(row.get("validation"), dict)]}]
    for farm in farms:
        farm_id = farm["id"]
        farm["status"] = "Participated in the recorded rounds"
        farm["test"] = None
        farm["losses"] = []
        for row in rounds:
            for local in row.get("client_training", []):
                if local.get("client_id") == farm_id:
                    farm["losses"].append({"round": row.get("round"), "loss": local.get("loss")})

    test = data.get("global_test", {})
    config = dict(config)
    config.setdefault("num_clients", len(farms))
    config.setdefault("rounds", len(rounds))
    config.setdefault("partition", partition_name)
    model_name = (f"rotating-{algorithm}-{data.get('run_id')}.pt" if rotating
                  else f"http-{algorithm}-{data.get('run_id')}.pt")
    model_path = path.parent / model_name
    checkpoint_files = list(path.parent.rglob("*.ckpt"))
    return {
        "id": str(path.relative_to(results_root).with_suffix("")),
        "type": "architecture",
        "runId": data.get("run_id"),
        "label": f"{coordination} · {partition_name} · {data.get('run_id', '')}",
        "source": str(path.relative_to(results_root)),
        "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "partition": partition_name,
        "algorithm": algorithm,
        "architecture": data.get("architecture", config.get("architecture", "leaf_cnn")),
        "coordination": coordination,
        "roundCount": len(rounds),
        "test": test,
        "models": [{"name": algorithm, "accuracy": test.get("accuracy"),
                    "macroF1": test.get("macro_f1"), "samples": test.get("samples")}],
        "series": series,
        "rounds": rounds,
        "farms": farms,
        "classCounts": dict(Counter(row.get("class_name", "unknown") for row in
                                     (read_json(data_dir / "train.json") or []))) if data_dir else {},
        "splitCounts": split_summary.get("split_counts", {}),
        "config": config,
        "stability": {},
        "payloadBytes": data.get("network_entity_body_bytes", data.get("communication_entity_body_bytes")),
        "elapsedSeconds": data.get("elapsed_seconds"),
        "locality": "Saved results · separate HTTP processes on one computer",
        "events": [],
        "checkpoints": {"count": len(checkpoint_files),
                        "bytes": sum(item.stat().st_size for item in checkpoint_files),
                        "latest": max((item.stat().st_mtime for item in checkpoint_files), default=None)},
        "modelBytes": model_path.stat().st_size if model_path.is_file() else None,
        "duplicateStatus": {"groupsInDataset": None, "groupsAcrossSplits": None,
                            "groupedBeforeSplit": bool(split_summary.get("duplicate_groups_considered"))},
    }


def build_gossip_ring_run(path: Path, data: dict, results_root: Path) -> dict:
    """Expose ring gossip while making its in-process simulation scope explicit."""
    config = data.get("config", {})
    farm_rows = data.get("farm_metadata", [])
    final_metrics = data.get("final_test_by_farm", {})
    rounds = data.get("rounds", [])
    farms = []
    for farm in farm_rows:
        farm_id = farm.get("farm_id", "Farm")
        farms.append({
            "id": farm_id,
            "samples": farm.get("train_samples", 0),
            "representedClasses": farm.get("represented_classes", 0),
            "classCounts": farm.get("class_counts", {}),
            "status": "Participated in the local ring simulation",
            "test": final_metrics.get(farm_id),
            "losses": [{"round": row.get("round"), "loss": local.get("loss")}
                       for row in rounds for local in row.get("local_training", [])
                       if local.get("farm_id") == farm_id],
        })
    validation_points = [{"round": row.get("round"),
                          "accuracy": row.get("mean_validation_accuracy")}
                         for row in rounds]
    dashboard_rounds = [{
        "round": row.get("round"), "status": "gossip committed",
        "participants": [farm["id"] for farm in farms],
        "sample_count": sum(farm["samples"] for farm in farms),
        "validation": {"accuracy": row.get("mean_validation_accuracy"),
                       "macro_f1": row.get("mean_validation_macro_f1")},
        "estimated_payload_bytes": row.get("estimated_model_payload_bytes"),
        "messages": row.get("directed_messages"),
        "edge_rms_disagreement": row.get("edge_rms_disagreement_after_gossip"),
    } for row in rounds]
    model_bytes = (rounds[0].get("estimated_model_payload_bytes", 0) // max(1, len(farms))
                   if rounds else 0)
    checkpoint_files = list(path.parent.glob("checkpoints/*/*.ckpt"))
    total_samples = next(iter(final_metrics.values()), {}).get("samples")
    accuracy = data.get("mean_final_test_accuracy")
    macro_f1 = data.get("mean_final_test_macro_f1")
    coordination = "Peer-to-peer ring gossip simulation"
    return {
        "id": str(path.relative_to(results_root).with_suffix("")),
        "type": "architecture", "status": data.get("status", "complete"),
        "runId": data.get("run_id"),
        "label": f"Ring gossip · {config.get('partition', 'partition')} · in-process simulation",
        "source": str(path.relative_to(results_root)),
        "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "partition": config.get("partition"), "algorithm": "equal-weight neighbor gossip",
        "architecture": config.get("architecture", "leaf_cnn"),
        "coordination": coordination, "roundCount": len(rounds),
        "test": {"accuracy": accuracy, "macro_f1": macro_f1, "samples": total_samples},
        "models": [{"name": "Ring gossip (mean across farm models)",
                    "accuracy": accuracy, "macroF1": macro_f1, "samples": total_samples}],
        "series": [{"name": "Mean farm validation accuracy", "metric": "validation accuracy",
                    "points": validation_points}],
        "rounds": dashboard_rounds, "farms": farms,
        "classCounts": data.get("global_class_counts", {}),
        "splitCounts": data.get("split_counts", {}),
        "config": config, "stability": {},
        "payloadBytes": data.get("estimated_parameter_payload_bytes"),
        "elapsedSeconds": data.get("elapsed_seconds_single_run"),
        "locality": "In-process synchronous ring simulation; no network transport",
        "events": [{"farm": "Ring", "message":
                    f"Round {row.get('round')}: {row.get('directed_messages')} directed state transfers; "
                    f"post-gossip edge RMS {row.get('edge_rms_disagreement_after_gossip', 0):.6g}"}
                   for row in rounds],
        "checkpoints": {"count": len(checkpoint_files),
                        "bytes": sum(item.stat().st_size for item in checkpoint_files),
                        "latest": max((item.stat().st_mtime for item in checkpoint_files), default=None)},
        "modelBytes": model_bytes,
        "duplicateStatus": {"groupsInDataset": None, "groupsAcrossSplits": None,
                            "groupedBeforeSplit": None},
    }


def build_dropout_comparison_runs(path: Path, data: dict, results_root: Path) -> list[dict]:
    """Expose a paired, intentionally aborted HTTP test as two archived runs."""
    runs = []
    for key, coordination in (("fixed", "Fixed HTTP coordinator"),
                              ("rotating", "Rotating HTTP aggregator")):
        artifact = data.get("architectures", {}).get(key)
        if not isinstance(artifact, dict):
            continue
        farms = []
        dropout = artifact.get("dropout", {})
        for farm_id in artifact.get("farms", []):
            failed = farm_id == dropout.get("farm_id")
            farms.append({"id": farm_id, "samples": 0, "representedClasses": 0,
                          "classCounts": {}, "status":
                          f"Stopped in round {dropout.get('round')}" if failed else
                          "Responded before the round was aborted"})
        rounds = artifact.get("rounds", [])
        run_id = artifact.get("run_id", key)
        runs.append({
            "id": f"{path.relative_to(results_root).with_suffix('')}:{key}",
            "type": "architecture", "runId": run_id,
            "label": f"{coordination} · planned worker dropout · {artifact.get('partition', '')}",
            "source": str(path.relative_to(results_root)),
            "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "partition": artifact.get("partition"), "algorithm": artifact.get("algorithm"),
            "architecture": artifact.get("config", {}).get("architecture", "leaf_cnn"),
            "coordination": coordination, "status": artifact.get("status"),
            "failedRound": artifact.get("failed_round"),
            "lastCommittedModelVersion": artifact.get("last_committed_model_version"),
            "dropout": dropout, "roundCount": len(rounds), "rounds": rounds,
            "farms": farms, "test": {}, "models": [], "series": [],
            "classCounts": {}, "splitCounts": {}, "config": artifact.get("config", {}),
            "stability": {}, "payloadBytes": None, "elapsedSeconds": None,
            "locality": "Saved evidence · worker failure injected on localhost",
            "events": [{"farm": "Coordinator", "message":
                        f"Round {artifact.get('failed_round')} was aborted. Last committed version: "
                        f"{artifact.get('last_committed_model_version')}"}],
            "checkpoints": {"count": 0, "bytes": 0, "latest": None},
            "modelBytes": None, "error": artifact.get("error"),
            "duplicateStatus": {"groupsInDataset": None, "groupsAcrossSplits": None,
                                "groupedBeforeSplit": False},
        })
    return runs


def build_centralized_matrix_runs(path: Path, data: dict,
                                  results_root: Path) -> list[dict]:
    """Show seed-aggregated centralized/federated comparisons, with no farm liveness."""
    protocol = data.get("protocol", {})
    diagnostics_path = path.parent / "extended-diagnostics.json"
    if not diagnostics_path.is_file():
        diagnostics_path = path.parent.parent / "extended-diagnostics.json"
    diagnostics = read_json(diagnostics_path) or {}
    runs = []
    for partition, metrics in sorted((data.get("summary") or {}).items()):
        def mean(name):
            return metrics.get(name, {}).get("mean")

        def spread(name):
            return metrics.get(name, {}).get("population_sd")

        partition_stability = diagnostics.get("round_stability", {}).get(partition, {})
        partition_farms = diagnostics.get("per_farm_test", {}).get(partition, {})
        per_farm = []
        for farm_id, farm_metrics in sorted(partition_farms.items()):
            samples = farm_metrics.get("test_samples_per_seed", {})
            scores = farm_metrics.get("metrics", {})
            per_farm.append({
                "id": farm_id,
                "samplesMin": samples.get("min"), "samplesMax": samples.get("max"),
                "accuracy": scores.get("accuracy", {}).get("mean"),
                "accuracySd": scores.get("accuracy", {}).get("population_sd"),
                "macroF1": scores.get("macro_f1", {}).get("mean"),
                "macroF1Sd": scores.get("macro_f1", {}).get("population_sd"),
            })
        per_class = diagnostics.get("per_class_recall", {}).get(partition, [])

        models = []
        for name, label in (("central", "Centralized pooled"),
                            ("fixed", "Fixed HTTP coordinator"),
                            ("rotating", "Rotating HTTP aggregator")):
            models.append({"name": label, "accuracy": mean(f"{name}_accuracy"),
                           "accuracySd": spread(f"{name}_accuracy"),
                           "macroF1": mean(f"{name}_macro_f1"),
                           "macroF1Sd": spread(f"{name}_macro_f1"),
                           "stability": partition_stability.get(name, {}).get("mean"),
                           "stabilitySd": partition_stability.get(name, {}).get("population_sd"),
                           "samples": protocol.get("test_samples")})
        central_test = {"accuracy": mean("central_accuracy"),
                        "macro_f1": mean("central_macro_f1"),
                        "samples": protocol.get("test_samples")}
        runs.append({
            "id": f"{path.relative_to(results_root).with_suffix('')}:{partition}",
            "type": "architecture", "summaryType": "centralized_federated_matrix",
            "runId": f"centralized-federated-{partition}",
            "label": f"Centralized and federated · {partition} · {len(protocol.get('seeds', []))} seeds",
            "source": str(path.relative_to(results_root)),
            "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "partition": partition, "algorithm": "fedavg",
            "architecture": protocol.get("architecture", "leaf_cnn"),
            "coordination": "Centralized vs. federated summary", "status": "complete",
            "roundCount": protocol.get("rounds", 0), "test": central_test,
            "testSd": spread("central_accuracy"), "models": models,
            "series": [], "rounds": [], "farms": [], "classCounts": {},
            "splitCounts": {}, "config": protocol,
            "seedCount": len(protocol.get("seeds", [])),
            "pairedRows": metrics.get("central_accuracy", {}).get("n", 0),
            "stabilityDefinition": diagnostics.get("stability_definition"),
            "perFarmTest": per_farm, "perClassRecall": per_class,
            "diagnosticsSource": ("extended-diagnostics.json" if diagnostics else None),
            "stability": {}, "payloadBytes": None, "elapsedSeconds": None,
            "locality": "Historical summary · pooled baseline and local federated processes",
            "events": [{"farm": "Sistema", "message":
                        f"Summary of {len(protocol.get('seeds', []))} paired seeds for {partition}"}],
            "checkpoints": {"count": 0, "bytes": 0, "latest": None},
            "modelBytes": None, "duplicateStatus": {"groupsInDataset": None,
                "groupsAcrossSplits": 0, "groupedBeforeSplit": True},
        })
    return runs


def build_centralized_replicate_runs(path: Path, data: dict,
                                     results_root: Path) -> list[dict]:
    """Expose pooled/FedAvg/FedProx paired metrics as historical summaries."""
    protocol = data.get("protocol", {})
    matrix_root = path.parent.parent
    replicate_data = read_json(matrix_root / "replicate-summary.json") or {}
    fedprox_key = f"fedprox_mu_{protocol.get('fedprox_mu', 0.01):g}"
    runs = []
    for partition, metrics in sorted((data.get("summary") or {}).items()):
        def mean(name):
            return metrics.get(name, {}).get("mean")

        def spread(name):
            return metrics.get(name, {}).get("population_sd")

        optimizer_aggregates = {
            row.get("method"): row for row in replicate_data.get("aggregates", [])
            if row.get("partition") == partition
        }
        farm_rows = {
            (row.get("method"), row.get("farm")): row
            for row in replicate_data.get("per_farm_aggregates", [])
            if row.get("partition") == partition
        }
        farm_ids = sorted({farm for _, farm in farm_rows if farm})
        per_farm_test = []
        for farm_id in farm_ids:
            method_metrics = {}
            test_samples = []
            for method, label in (("fedavg", "FedAvg"), (fedprox_key, "FedProx")):
                row = farm_rows.get((method, farm_id))
                if not row:
                    continue
                method_metrics[label] = {
                    "accuracy": row.get("accuracy", {}).get("mean"),
                    "accuracySd": row.get("accuracy", {}).get("sample_sd"),
                    "macroF1": row.get("macro_f1", {}).get("mean"),
                    "macroF1Sd": row.get("macro_f1", {}).get("sample_sd"),
                }
                samples = row.get("samples_mean")
                if samples is not None:
                    test_samples.append(samples)
            per_farm_test.append({
                "id": farm_id,
                "samplesMean": sum(test_samples) / len(test_samples) if test_samples else None,
                "models": method_metrics,
            })

        class_names = replicate_data.get("class_names", [])
        fedavg_classes = optimizer_aggregates.get("fedavg", {})
        fedprox_classes = optimizer_aggregates.get(fedprox_key, {})
        per_class_recall = []
        for index, class_name in enumerate(class_names):
            row = {
                "class_name": class_name,
                "test_support_per_seed": (
                    fedavg_classes.get("per_class_support_mean", [])[index]
                    if index < len(fedavg_classes.get("per_class_support_mean", [])) else None
                ),
            }
            for label, aggregate in (("FedAvg", fedavg_classes), ("FedProx", fedprox_classes)):
                means = aggregate.get("per_class_recall_mean", [])
                spreads = aggregate.get("per_class_recall_sample_sd", [])
                if index < len(means):
                    row[label] = {
                        "mean": means[index],
                        "sample_sd": spreads[index] if index < len(spreads) else None,
                    }
            per_class_recall.append(row)

        models = []
        for name, label in (("central", "Centralized pooled"),
                            ("fedavg", "FedAvg"), ("fedprox", "FedProx")):
            stability_key = fedprox_key if name == "fedprox" else name
            stability = optimizer_aggregates.get(stability_key, {}).get("s_delta_accuracy", {})
            models.append({"name": label, "accuracy": mean(f"{name}_accuracy"),
                           "accuracySd": spread(f"{name}_accuracy"),
                           "macroF1": mean(f"{name}_macro_f1"),
                           "macroF1Sd": spread(f"{name}_macro_f1"),
                           "stability": stability.get("mean"),
                           "stabilitySd": stability.get("sample_sd"),
                           "samples": protocol.get("test_samples")})
        central_test = {"accuracy": mean("central_accuracy"),
                        "macro_f1": mean("central_macro_f1"),
                        "samples": protocol.get("test_samples")}
        runs.append({
            "id": f"{path.relative_to(results_root).with_suffix('')}:{partition}",
            "type": "architecture", "summaryType": "centralized_federated_matrix",
            "summaryScope": "optimizer_comparison",
            "runId": f"centralized-training-{partition}",
            "label": f"Centralized, FedAvg, FedProx · {partition} · {len(protocol.get('seeds', []))} seeds",
            "source": str(path.relative_to(results_root)),
            "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "partition": partition, "algorithm": "FedAvg / FedProx",
            "architecture": protocol.get("architecture", "leaf_cnn"),
            "coordination": "Centralized vs. federated optimization summary", "status": "complete",
            "roundCount": protocol.get("rounds", 0), "test": central_test,
            "testSd": spread("central_accuracy"), "models": models,
            "series": [], "rounds": [], "farms": [], "classCounts": {},
            "splitCounts": {}, "config": protocol,
            "seedCount": len(protocol.get("seeds", [])),
            "pairedRows": metrics.get("central_accuracy", {}).get("n", 0),
            "diagnosticMethods": ["FedAvg", "FedProx"],
            "perFarmTest": per_farm_test,
            "perClassRecall": per_class_recall,
            "diagnosticsSource": ("replicate-summary.json" if replicate_data else None),
            "stability": {}, "payloadBytes": None, "elapsedSeconds": None,
            "locality": "Historical summary · pooled training and saved federated metrics",
            "events": [{"farm": "Sistema", "message":
                        f"Summary of {len(protocol.get('seeds', []))} seeds for {partition}"}],
            "checkpoints": {"count": 0, "bytes": 0, "latest": None},
            "modelBytes": None, "duplicateStatus": {"groupsInDataset": None,
                "groupsAcrossSplits": 0, "groupedBeforeSplit": True},
        })
    return runs


def build_expanded_budget_pilot_run(path: Path, data: dict,
                                    results_root: Path) -> dict:
    """Expose the single-seed >100-images/class pilot without implying replication."""
    config = data.get("config", {})
    centralized = data.get("centralized", {}).get("models", {}).get("centralized", {})
    federated = data.get("federated", {}).get("models", {})
    test_models = [("Centralized pooled", centralized)]
    test_models.extend((name, result) for name, result in federated.items())
    models = []
    for name, result in test_models:
        metrics = result.get("global_test", {})
        models.append({"name": name, "accuracy": metrics.get("accuracy"),
                       "macroF1": metrics.get("macro_f1"),
                       "samples": metrics.get("samples")})
    central_test = centralized.get("global_test", {})
    return {
        "id": str(path.relative_to(results_root).with_suffix("")),
        "type": "architecture", "summaryType": "centralized_federated_matrix",
        "summaryScope": "expanded_budget_pilot",
        "runId": data.get("run_id"),
        "label": f"150-image/class pilot · {data.get('partition')} · seed {data.get('seed')}",
        "source": str(path.relative_to(results_root)),
        "artifactUpdatedAt": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "partition": data.get("partition"), "algorithm": "FedAvg / FedProx",
        "architecture": data.get("architecture", config.get("architecture", "leaf_cnn")),
        "coordination": "Single-seed centralized and federated pilot", "status": data.get("status"),
        "roundCount": config.get("rounds", 0),
        "test": {"accuracy": central_test.get("accuracy"),
                 "macro_f1": central_test.get("macro_f1"),
                 "samples": central_test.get("samples")},
        "models": models, "series": [], "rounds": [], "farms": [],
        "classCounts": {}, "splitCounts": data.get("split_counts", {}),
        "config": config, "seedCount": 1, "pairedRows": 1,
        "perFarmTest": [], "perClassRecall": [], "stability": {},
        "payloadBytes": None, "elapsedSeconds": None,
        "locality": "Local pilot with one seed",
        "events": [{"farm": "Sistema", "message":
                    "Completed pilot with 150 training images per class and a shared test set"}],
        "checkpoints": {"count": 0, "bytes": 0, "latest": None},
        "modelBytes": None,
        "duplicateStatus": {"groupsInDataset": None, "groupsAcrossSplits": 0,
                            "groupedBeforeSplit": True},
    }


def collect_runs(results_root: Path) -> dict:
    sources = discover_run_artifacts(results_root)
    runs = []
    for path in sources:
        data = read_json(path)
        if not isinstance(data, dict):
            continue
        if path.name == "result.json" and any(run.get("runId") == data.get("run_id") for run in runs):
            continue
        try:
            if data.get("experiment_type") == "matched_worker_dropout_comparison":
                runs.extend(build_dropout_comparison_runs(path, data, results_root))
            elif data.get("experiment_type") == "centralized_federated_matrix":
                runs.extend(build_centralized_matrix_runs(path, data, results_root))
            elif data.get("experiment_type") == "centralized_replicate_comparison":
                runs.extend(build_centralized_replicate_runs(path, data, results_root))
            elif data.get("experiment_type") == "peer_gossip_ring_simulation":
                runs.append(build_gossip_ring_run(path, data, results_root))
            elif data.get("experiment_type") == "expanded_budget_single_seed_pilot":
                runs.append(build_expanded_budget_pilot_run(path, data, results_root))
            elif "models" in data:
                runs.append(build_experiment_run(path, data, results_root))
            elif "rounds" in data and "global_test" in data:
                if data.get("transport", "").startswith("direct_http") or path.name.startswith(("http-fed", "rotating-fed")):
                    runs.append(build_http_architecture_run(path, data, results_root))
                else:
                    runs.append(build_rabbitmq_run(path, data, results_root))
        except (OSError, TypeError, ValueError, KeyError):
            continue
    runs.sort(key=lambda run: (run["type"] != "rabbitmq", run["label"]))
    audit = (read_json(results_root / "dataset_audit_full.json")
             or read_json(results_root / "dataset_audit.json") or {})
    external_validation = read_json(
        results_root / "external-validation" / "plantdoc" / "plantdoc-evaluation.json")
    if isinstance(external_validation, dict):
        external_validation = {
            "status": external_validation.get("status"),
            "dataset": external_validation.get("dataset"),
            "sourceRepository": external_validation.get("source_repository"),
            "sourceCommit": external_validation.get("source_commit"),
            "license": external_validation.get("license"),
            "imageCount": external_validation.get("image_count"),
            "categoryCount": external_validation.get("category_count"),
            "scopeNote": external_validation.get("scope_note"),
            "acrossSeedSummary": external_validation.get("across_seed_summary", {}),
            "models": [{"name": row.get("model"),
                        "accuracy": row.get("accuracy_top1"),
                        "macroF1": row.get("macro_f1_27_classes"),
                        "macroRecall": row.get("macro_recall_27_classes"),
                        "coverage": row.get("top1_prediction_coverage_in_mapped_classes"),
                        "ece": row.get("ece_top1_15_bins")}
                       for row in external_validation.get("models", [])],
            "source": "external-validation/plantdoc/plantdoc-evaluation.json",
        }
    else:
        external_validation = None
    return {"generatedAt": datetime.now(timezone.utc).isoformat(),
            "source": "saved local artifacts; no broker connection",
            "datasetAudit": audit, "runs": runs,
            "externalValidation": external_validation}


def build_live_rabbitmq_run(results_root: Path, coordinator: dict, workers: list[dict]) -> dict:
    partition = coordinator.get("partition", "iid")
    data_dir = Path(coordinator["data_dir"]) if coordinator.get("data_dir") else None
    farms, summary = read_partition(results_root, partition, data_dir)
    rounds = coordinator.get("round_metrics", [])
    workers_by_id = {row["farm_id"]: row for row in workers}
    if not farms:
        farms = [{"id": farm, "samples": workers_by_id.get(farm, {}).get("samples"), "classCounts": {}}
                 for farm in coordinator.get("expected_farms", workers_by_id)]
    class_counts: Counter = Counter()
    series = []
    for farm in farms:
        farm_id = farm["id"]
        worker = workers_by_id.get(farm_id, {})
        farm["status"] = "Not invited" if farm_id not in coordinator.get("active_farms", workers_by_id) else worker.get("event")
        farm["online"] = bool(worker.get("process_alive"))
        farm["losses"] = [{"round": row["round"], "loss": row["accepted_client_losses"][farm_id]}
                          for row in rounds if farm_id in row.get("accepted_client_losses", {})]
        class_counts.update(farm.get("classCounts", {}))
        series.append({"name": farm_id, "metric": "local training loss", "points": farm["losses"]})
    events = [{"farm": "Coordinator", "message": f"Round {row['round']} committed · {len(row['participants'])} farms"}
              for row in rounds]
    if coordinator.get("event"):
        events.append({"farm": "Coordinator", "message": coordinator["event"]})
    run_id = coordinator["run_id"]
    config = coordinator.get("config", {})
    return {
        "id": f"live-{run_id}", "runId": run_id, "runName": coordinator.get("run_name"),
        "type": "rabbitmq", "isLive": True, "phase": coordinator.get("phase"),
        "algorithm": coordinator.get("algorithm"), "architecture": coordinator.get("architecture"),
        "aggregationRule": coordinator.get("aggregation_rule"), "partition": partition,
        "config": config, "plannedRounds": coordinator.get("total_rounds"),
        "rounds": rounds, "roundCount": len(rounds), "farms": farms, "classCounts": dict(class_counts),
        "referenceRounds": sample_weighted_reference(results_root, Path(config.get("output_dir") or ""),
                                                     coordinator.get("aggregation_rule"), partition),
        "splitCounts": summary.get("split_counts", {}), "models": [], "series": series, "events": events,
        "payloadBytes": coordinator.get("payload_bytes", 0), "checkpoints": {"count": len(rounds)},
        "source": "live/coordinator.json", "locality": "Coordinator and farm telemetry",
    }


def collect_http_status(results_root: Path) -> tuple[dict, list[dict]] | None:
    candidates = []
    for folder in http_catalog_folders(results_root):
        status = read_json(folder / "status.json") or {}
        if status.get("transport") == "http":
            active = status.get("status") == "running" and process_is_fresh(status)
            candidates.append((active, status.get("event_at", ""), folder, status))
    if not candidates:
        return None

    active, _, folder, status = max(candidates, key=lambda item: item[:3])
    first_stage = "rotating" if status.get("mode") == "rotating" else "fixed"
    stage, rounds, workers = read_http_snapshot(folder, status["num_clients"], first_stage)
    current = rounds[-1] if rounds else {}
    run_id = current.get("run_id", f"{folder.name}-{stage}")
    phase = current.get("phase", "waiting_for_workers")
    event = current.get("event", "Preparing manifests and starting farm processes")
    if not active and phase != "failed":
        phase = {"complete": "finished", "failed": "failed"}.get(status["status"], "stopped")
        event = status["phase"] if phase != "stopped" else "Experiment stopped"
    committed = [row["metrics"] for row in rounds if "metrics" in row]
    accepted = current.get("accepted_farms", [])
    failures = current.get("failures", {})
    for worker in workers:
        farm = worker["farm_id"]
        worker["process_alive"] = active and process_is_fresh(worker) and worker.get("status") == "running"
        if farm in failures and worker.get("phase") != "dropped":
            worker.update(phase="failed", event=failures[farm])
        elif farm in accepted:
            worker.update(phase="accepted", event=f"Round {current['round']} update accepted")
        elif worker.get("phase") not in ("dropped", "stopped") and worker.get("round") != current.get("round"):
            worker.update(phase="ready", event="Waiting for the current round", epoch=None)

    coordinator = {
        "transport": "http", "experiment": status["experiment"], "stage": stage, "coordination":
        "Rotating HTTP aggregator" if stage == "rotating" else "Fixed HTTP coordinator",
        "aggregator_id": current.get("aggregator_id"), "run_active": active,
        "process_alive": active, "run_id": run_id,
        "run_name": folder.name, "event_at": status["event_at"],
        "event": event, "phase": phase, "partition": status["partition"],
        "round": current.get("round"), "total_rounds": status["total_rounds"],
        "round_metrics": committed, "last_committed_version": len(committed),
        "accepted_farms": accepted, "ready_farms": [w["farm_id"] for w in workers if w["process_alive"]],
        "quorum": len(workers), "expected_farms": [w["farm_id"] for w in workers],
        "algorithm": status["algorithm"], "architecture": status["architecture"],
        "config": {"num_clients": len(workers), "local_epochs": status["local_epochs"]},
        "data_dir": str(folder / "prepared/data"), "source": str(folder.relative_to(results_root)),
        "results_saved": status["status"] == "complete",
    }
    return coordinator, workers


def build_live_http_run(results_root: Path, coordinator: dict, workers: list[dict]) -> dict:
    # The dashboard's round/farm views share one run schema across transports.
    run = build_live_rabbitmq_run(results_root, coordinator, workers)
    series = [{"name": "Global validation", "metric": "validation accuracy", "points": [
        dict(row["validation"], round=row["round"]) for row in run["rounds"]]}]
    return dict(run, type="architecture", coordination=coordinator["coordination"], series=series,
                label=f"{coordinator['coordination']} · {run['partition']}",
                source=coordinator["source"], locality="Local HTTP farm processes")


def collect_live_status(results_root: Path) -> dict:
    live_root = results_root / "live"
    coordinator = dict(read_json(live_root / "coordinator.json") or {})
    workers_dir = live_root / "workers"
    terminal_states = ("finished", "stopped", "failed")
    coordinator["process_alive"] = process_is_fresh(coordinator)
    phase = coordinator.get("phase")
    coordinator["run_active"] = coordinator["process_alive"] and phase not in terminal_states
    http = collect_http_status(results_root)
    if http and (http[0]["run_active"] or not coordinator["run_active"]
                 and http[0]["event_at"] >= coordinator.get("event_at", "")):
        http_coordinator, http_workers = http
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "coordinator": http_coordinator, "workers": http_workers,
            "active_run": build_live_http_run(results_root, http_coordinator, http_workers)
            if http_coordinator["run_active"] else None,
            "system_active": http_coordinator["run_active"],
            "status_directory": http_coordinator["source"],
        }
    # Reconcile worker records only after the coordinator's liveness is known.
    workers_by_id = {}
    if workers_dir.is_dir():
        for path in sorted(workers_dir.glob("farm-*.json")):
            record = read_json(path)
            if isinstance(record, dict) and (process_is_fresh(record) or record.get("status") in terminal_states):
                record = dict(record)
                record["process_alive"] = record.get("status") not in terminal_states
                record["source"] = "local_heartbeat"
                workers_by_id[record.get("farm_id", path.stem)] = record
    for farm_id, remote in (coordinator.get("workers") or {}).items():
        local = workers_by_id.get(farm_id)
        reporting_startup = (phase == "waiting_for_workers"
                             and farm_id in coordinator.get("ready_farms", []))
        if coordinator["run_active"] and (reporting_startup
                                          or remote.get("run_id") == coordinator.get("run_id")):
            record = dict(remote)
            record["source"] = "rabbitmq_status"
            record["process_alive"] = record.get("status") not in terminal_states and process_is_fresh(record)
            if local and (local.get("updated_at") or "") >= (record.get("updated_at") or ""):
                continue
            workers_by_id[farm_id] = record
        elif local:
            workers_by_id[farm_id] = local
        else:
            workers_by_id.pop(farm_id, None)
    workers = list(workers_by_id.values())
    for farm_id in ("farm-1", "farm-2", "farm-3"):
        if farm_id not in workers_by_id:
            workers.append({"farm_id": farm_id, "status": "not_started", "phase": "offline",
                            "process_alive": False, "event": "Worker heartbeat is stale or missing"})
    workers.sort(key=lambda row: row.get("farm_id", ""))
    workers_active = any(row["process_alive"] for row in workers)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "coordinator": coordinator,
        "workers": workers,
        "active_run": build_live_rabbitmq_run(results_root, coordinator, workers)
        if coordinator["run_active"] and coordinator.get("run_id") else None,
        "system_active": coordinator["run_active"] or workers_active,
        "status_directory": "live/",
        "note": "Current farm cards use fresh worker heartbeats; a stopped coordinator's round and quorum are the last saved run.",
    }


def collect_dashboard_runs(results_root: Path, also_results: tuple[Path, ...]) -> dict:
    data = collect_runs(results_root)
    for index, root in enumerate(also_results, start=1):
        extra = collect_runs(root)
        data["runs"].extend(dict(run, id=f"{index}:{run['id']}") for run in extra["runs"])
    return data


def collect_dashboard_live(results_root: Path, also_results: tuple[Path, ...]) -> dict:
    sources = [(root, collect_live_status(root)) for root in (results_root, *also_results)]
    root, status = max(sources, key=lambda item: (bool(item[1]["active_run"]),
                                                item[1]["coordinator"].get("event_at", "")))
    if not status["active_run"]:
        # Idle RabbitMQ workers can still be connected while reviewing HTTP results.
        _, workers_status = max(sources, key=lambda item: sum(w["process_alive"] for w in item[1]["workers"]))
        status["workers"] = workers_status["workers"]
        status["system_active"] = workers_status["system_active"]
    status["results_root"] = (root.relative_to(PROJECT_ROOT).as_posix()
                              if root.is_relative_to(PROJECT_ROOT) else str(root))
    return status


def make_handler(results_root: Path, also_results: tuple[Path, ...] = ()):
    class DashboardHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

        def end_headers(self):
            if urlparse(getattr(self, "path", "")).path in ("/", "/index.html", "/experiments.html"):
                self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
            route = urlparse(self.path).path
            if route == "/api/experiments":
                payload = json.dumps(collect_experiments(results_root, also_results), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if route == "/api/data":
                payload = json.dumps(collect_dashboard_runs(results_root, also_results), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                if "gzip" in self.headers.get("Accept-Encoding", "").lower():
                    payload = gzip.compress(payload, compresslevel=5)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if route == "/api/live":
                status = collect_dashboard_live(results_root, also_results)
                payload = json.dumps(status, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if route == "/health":
                payload = b'{"status":"ok","mode":"read-only"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            return super().do_GET()

        def log_message(self, format: str, *args):
            print(f"[{self.log_date_time_string()}] {format % args}")

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("federated/results"))
    parser.add_argument("--also-results", type=Path, action="append", default=[],
                        help="include another local results directory (repeat to add more)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    results_root = args.results.resolve()
    extra_roots = tuple(root for root in dict.fromkeys(path.resolve() for path in args.also_results)
                        if root != results_root)
    if not results_root.is_dir():
        raise SystemExit(f"results directory does not exist: {results_root}")
    for root in extra_roots:
        if root.exists() and not root.is_dir():
            parser.error(f"additional results path is not a directory: {root}")
    with ThreadingHTTPServer((args.host, args.port), make_handler(results_root, extra_roots), bind_and_activate=False) as server:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            server.allow_reuse_address = False
            server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            server.server_bind()
            server.server_activate()
        except OSError as exc:
            raise SystemExit(f"Cannot start dashboard on {args.host}:{args.port}: {exc}") from None
        folders = ", ".join(map(str, (results_root, *extra_roots)))
        print(f"Dashboard: http://{args.host}:{args.port} (read-only, artifacts: {folders})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Dashboard stopped.")


if __name__ == "__main__":
    main()
