"""Validation helpers for direct HTTP farm-model messages."""
from __future__ import annotations

import math


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def validate_fit_instruction(metadata: dict, *, farm_id: str, partition: str,
                             architecture: str, last_completed_round: int) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("fit instruction metadata must be an object")
    if metadata.get("schema_version") != 1 or metadata.get("message_type") != "fit_instruction":
        raise ValueError("unsupported fit instruction schema or message type")
    _nonempty_string(metadata.get("run_id"), "run_id")
    if metadata.get("farm_id") != farm_id:
        raise ValueError("instruction targets a different farm")
    if metadata.get("partition") != partition:
        raise ValueError("instruction partition does not match worker partition")
    if metadata.get("architecture") != architecture:
        raise ValueError("instruction architecture does not match worker architecture")
    round_number = _positive_int(metadata.get("round"), "round")
    version = _nonnegative_int(metadata.get("model_version"), "model_version")
    if round_number != last_completed_round + 1 or version != round_number - 1:
        raise ValueError("fit instruction round/model version is stale or out of sequence")
    if metadata.get("algorithm") not in {"fedavg", "fedprox"}:
        raise ValueError("algorithm must be fedavg or fedprox")
    if metadata.get("aggregation_rule") not in {"sample_weighted", "equal_client"}:
        raise ValueError("unsupported aggregation rule")
    _positive_int(metadata.get("local_epochs"), "local_epochs")
    learning_rate = metadata.get("learning_rate")
    mu = metadata.get("mu")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(mu, bool) or not isinstance(mu, (int, float)) or not math.isfinite(mu) or mu < 0:
        raise ValueError("mu must be finite and non-negative")


def validate_fit_result(metadata: dict, *, run_id: str, round_number: int,
                        model_version: int, farm_id: str, architecture: str,
                        aggregation_rule: str) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("fit result metadata must be an object")
    expected = {"schema_version": 1, "message_type": "fit_result", "run_id": run_id,
                "round": round_number, "model_version": model_version,
                "farm_id": farm_id, "architecture": architecture,
                "aggregation_rule": aggregation_rule}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"fit result {key} does not match the active round")
    _positive_int(metadata.get("sample_count"), "sample_count")
    loss = metadata.get("training_loss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise ValueError("training_loss must be finite")
