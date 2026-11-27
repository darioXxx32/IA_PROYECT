"""Deterministic leader and model-version rules for the rotating HTTP protocol."""
from __future__ import annotations


def _validate_roster(farms: list[str]) -> None:
    if (not isinstance(farms, list) or not farms
            or any(not isinstance(farm, str) or not farm.strip() for farm in farms)
            or len(set(farms)) != len(farms)):
        raise ValueError("farm roster must contain unique, non-empty farm IDs")


def _positive_round(round_number: object) -> int:
    if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number <= 0:
        raise ValueError("round must be a positive integer")
    return round_number


def select_aggregator(farms: list[str], round_number: int) -> str:
    """Select farm[(round - 1) mod K], preserving the declared roster order."""
    _validate_roster(farms)
    number = _positive_round(round_number)
    return farms[(number - 1) % len(farms)]


def _validate_envelope(metadata: dict, *, message_type: str,
                       farms: list[str]) -> None:
    _validate_roster(farms)
    if not isinstance(metadata, dict):
        raise ValueError("protocol metadata must be an object")
    if metadata.get("schema_version") != 1 or metadata.get("message_type") != message_type:
        raise ValueError(f"unsupported {message_type} schema or message type")
    run_id = metadata.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if metadata.get("farms") != farms:
        raise ValueError("farm roster differs from the active run")


def validate_round_command(metadata: dict, *, farm_id: str, farms: list[str],
                           last_committed_round: int) -> None:
    """Reject a round unless this process is the elected next aggregator."""
    _validate_envelope(metadata, message_type="aggregate_round", farms=farms)
    if farm_id not in farms:
        raise ValueError("this farm is not a member of the active run")
    round_number = _positive_round(metadata.get("round"))
    version = metadata.get("model_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != round_number - 1:
        raise ValueError("round command has an inconsistent global model version")
    if round_number != last_committed_round + 1:
        raise ValueError("aggregate command is stale or skips a model version")
    expected = select_aggregator(farms, round_number)
    if metadata.get("aggregator_id") != expected or farm_id != expected:
        raise ValueError(f"round {round_number} aggregator must be {expected}")
    expected_sender = "launcher" if round_number == 1 else select_aggregator(farms, round_number - 1)
    if metadata.get("sender_id") != expected_sender:
        raise ValueError(f"round {round_number} must be handed off by {expected_sender}")


def validate_version_commit(metadata: dict, *, farm_id: str, farms: list[str],
                            last_committed_round: int,
                            last_commit_digest: str | None = None) -> bool:
    """Validate a commit; return False only for an exact idempotent replay."""
    _validate_envelope(metadata, message_type="round_commit", farms=farms)
    if farm_id not in farms:
        raise ValueError("this farm is not a member of the active run")
    round_number = _positive_round(metadata.get("round"))
    version = metadata.get("model_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != round_number:
        raise ValueError("commit model version must equal its round")
    expected = select_aggregator(farms, round_number)
    if metadata.get("aggregator_id") != expected or metadata.get("sender_id") != expected:
        raise ValueError(f"round {round_number} commit must name aggregator {expected}")
    digest = metadata.get("model_digest")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError("model_digest must be a non-empty string")
    if round_number == last_committed_round:
        if digest == last_commit_digest:
            return False
        raise ValueError("duplicate commit conflicts with the stored model digest")
    if round_number != last_committed_round + 1:
        raise ValueError("commit is stale or skips a model version")
    return True
