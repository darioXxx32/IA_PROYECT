"""Build durable summaries for intentionally aborted local worker runs."""
from __future__ import annotations

from pathlib import Path


def artifact_reference(path: Path, root: Path) -> str:
    """Use repository-relative paths when the evidence lives inside the project."""
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def build_dropout_artifact(*, architecture: str, run_id: str, partition: str,
                           algorithm: str, aggregation_rule: str, farms: list[str],
                           completed_rounds: list[dict], failed_round: int,
                           failed_farm: str, last_committed_model_version: int,
                           error: str, config: dict, logs: list[str] | None = None,
                           failure_detail: str | None = None) -> dict:
    if architecture not in {"fixed", "rotating"}:
        raise ValueError("architecture must be fixed or rotating")
    if failed_round <= 0 or not 0 <= last_committed_model_version < failed_round:
        raise ValueError("failed round must follow the last committed model version")
    committed = []
    for row in sorted(completed_rounds, key=lambda row: row.get("round", 0)):
        clean = {key: row[key] for key in (
            "round", "model_version", "status", "participants", "sample_count",
            "aggregator_id", "next_aggregator_id", "aggregation_rule",
            "model_digest", "network_entity_body_bytes_total", "round_seconds")
                 if key in row}
        validation = row.get("validation")
        if isinstance(validation, dict):
            clean["validation"] = {key: validation[key] for key in ("accuracy", "macro_f1")
                                   if key in validation}
        network = row.get("network_entity_body_bytes")
        if isinstance(network, (int, float)):
            clean["network_entity_body_bytes"] = network
        committed.append(clean)
    if any(row.get("round") != index or row.get("model_version") != index
           for index, row in enumerate(committed, start=1)):
        raise ValueError("completed rounds must have contiguous matching versions")
    if len(committed) != last_committed_model_version:
        raise ValueError("completed rounds do not match the last committed version")
    failed = {"round": failed_round, "model_version": failed_round,
              "status": "aborted", "participants": [farm for farm in farms
                                                        if farm != failed_farm],
              "failed_farm": failed_farm, "error": error}
    if architecture == "rotating" and farms:
        leader = farms[(failed_round - 1) % len(farms)]
        failed["aggregator_id"] = leader
        if failed_farm == leader:
            failed["participants"] = []
    return {
        "schema_version": 1, "experiment_type": "worker_dropout",
        "architecture": architecture, "transport": "direct_http_dropout_test",
        "run_id": run_id, "status": "aborted", "failed_round": failed_round,
        "dropout": {"farm_id": failed_farm, "round": failed_round},
        "last_committed_model_version": last_committed_model_version,
        "partition": partition, "algorithm": algorithm,
        "aggregation_rule": aggregation_rule, "farms": list(farms),
        "rounds": committed + [failed], "config": dict(config),
        "error": error, "failure_detail": failure_detail,
        "logs": list(logs or []),
        "global_test": {}, "network_entity_body_bytes": None,
        "elapsed_seconds": None,
    }


def render_dropout_report(artifacts: list[dict]) -> str:
    lines = ["# Planned worker-dropout comparison", "",
             "The same local fail-stop schedule was used for both HTTP coordination paths.",
             "", "| Architecture | Failed farm | Aborted round | Last committed version | Outcome |",
             "|---|---|---:|---:|---|"]
    for artifact in artifacts:
        lines.append(
            f"| {artifact['architecture'].title()} | {artifact['dropout']['farm_id']} "
            f"| {artifact['failed_round']} "
            f"| {artifact['last_committed_model_version']} | {artifact['error']} |")
    lines += ["", "## Interpretation", "",
              "This is a controlled process-failure test on one workstation using loopback HTTP. "
              "It checks whether the round barrier prevents a partial worker response from being "
              "committed. It does not measure recovery, retries, leader election, consensus, "
              "multi-host networking, or model quality. The rotating path requires all farms and "
              "has no re-election; the fixed path also aborts when its required worker response "
              "is missing. A last committed version of 0 means the failure occurred before any round "
              "was committed.",
              ""]
    return "\n".join(lines)


def validate_dropout_pair(fixed: dict, rotating: dict) -> dict:
    checks = {
        "same_partition": fixed.get("partition") == rotating.get("partition"),
        "same_algorithm": fixed.get("algorithm") == rotating.get("algorithm"),
        "same_aggregation_rule": fixed.get("aggregation_rule") == rotating.get("aggregation_rule"),
        "same_dropout": fixed.get("dropout") == rotating.get("dropout"),
        "same_last_committed_version": (
            fixed.get("last_committed_model_version") ==
            rotating.get("last_committed_model_version")),
        "both_aborted": fixed.get("status") == rotating.get("status") == "aborted",
    }
    return {"matched": all(checks.values()), "checks": checks}
