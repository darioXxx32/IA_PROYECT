"""Small, explicit test hooks for deterministic fail-stop process experiments."""
from __future__ import annotations


def make_dropout_plan(farm_id: str | None, round_number: int | None) -> dict | None:
    if farm_id is None and round_number is None:
        return None
    if not isinstance(farm_id, str) or not farm_id.strip():
        raise ValueError("dropout farm ID is required when configuring a dropout round")
    if (isinstance(round_number, bool) or not isinstance(round_number, int)
            or round_number <= 0):
        raise ValueError("dropout round must be a positive integer")
    return {"farm_id": farm_id, "round": round_number}


def should_drop_fit(farm_id: str, round_number: int, plan: dict | None) -> bool:
    if plan is None:
        return False
    return farm_id == plan["farm_id"] and round_number == plan["round"]
