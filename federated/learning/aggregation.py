"""Aggregation topologies used by the local FL experiments."""
from __future__ import annotations

from collections import defaultdict
import math

import torch


def _state_average(states: list[dict[str, torch.Tensor]], weights: list[float]) -> dict:
    if not states or len(states) != len(weights):
        raise ValueError("states and positive weights must be non-empty and aligned")
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("aggregation weights must be finite and positive")
    total = sum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("total aggregation weight must be finite and positive")
    keys = list(states[0])
    if any(list(state) != keys for state in states):
        raise ValueError("model states must have matching ordered keys")
    for key in keys:
        reference = states[0][key]
        if any(state[key].shape != reference.shape or state[key].dtype != reference.dtype
               for state in states[1:]):
            raise ValueError(f"model state tensor {key!r} has incompatible shape or dtype")
    result = {}
    for key in keys:
        if states[0][key].is_floating_point():
            result[key] = sum(state[key] * (weight / total)
                              for state, weight in zip(states, weights))
        else:
            result[key] = states[0][key].clone()
    return result


def weighted_state_average(states: list[dict[str, torch.Tensor]], sample_counts: list[int]) -> dict:
    """Average model states in proportion to the samples represented by each client."""
    if any(not isinstance(count, int) or isinstance(count, bool) or count <= 0
           for count in sample_counts):
        raise ValueError("sample counts must be positive integers")
    return _state_average(states, [float(count) for count in sample_counts])


def equal_state_average(states: list[dict[str, torch.Tensor]]) -> dict:
    """Give every responding client the same influence, regardless of its data size."""
    if not states:
        raise ValueError("at least one model state is required")
    return _state_average(states, [1.0] * len(states))


def hierarchical_average(states_by_farm: dict[str, dict[str, torch.Tensor]],
                         samples_by_farm: dict[str, int],
                         regions: dict[str, list[str]]) -> tuple[dict, dict]:
    """Aggregate farm updates at gateways, then aggregate regional models globally."""
    farms = set(states_by_farm)
    assigned = [farm for members in regions.values() for farm in members]
    if not farms.issubset(set(assigned)) or len(assigned) != len(set(assigned)):
        raise ValueError("each responding farm must belong to exactly one gateway")
    regional_states = []
    regional_samples = []
    regional_details = {}
    for region, members in regions.items():
        active = [farm for farm in members if farm in states_by_farm]
        if not active:
            continue
        counts = [samples_by_farm[farm] for farm in active]
        state = weighted_state_average([states_by_farm[farm] for farm in active], counts)
        total = sum(counts)
        regional_states.append(state)
        regional_samples.append(total)
        regional_details[region] = {"members": active, "samples": total}
    return weighted_state_average(regional_states, regional_samples), regional_details
