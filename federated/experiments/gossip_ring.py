"""Synchronous, in-process ring-gossip simulation for CNN model states.

This is an algorithm/protocol simulation, not a networked peer-to-peer service.
Each farm sends its locally trained state to the next farm in a directed ring;
each receiver mixes the incoming state with its own using a doubly stochastic
0.5/0.5 rule. No coordinator computes or broadcasts a global model.
"""
from __future__ import annotations

import copy
from typing import Any

import torch


def mix_ring_states(states: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    """Return one synchronous gossip step for an ordered directed ring.

    Farm ``i`` sends to ``(i + 1) mod K``. Thus farm ``i`` receives from
    ``(i - 1) mod K`` and averages that state with its own. All inputs are read
    before any output is produced, so updates are synchronous and versioned.
    """
    if len(states) < 2:
        raise ValueError("a ring requires at least two farm states")
    keys = list(states[0])
    if not keys or any(list(state) != keys for state in states):
        raise ValueError("ring states must have the same ordered tensor keys")
    for key in keys:
        reference = states[0][key]
        if not isinstance(reference, torch.Tensor):
            raise TypeError(f"state value {key!r} is not a tensor")
        for state in states[1:]:
            value = state[key]
            if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
                    or value.dtype != reference.dtype):
                raise ValueError(f"ring state tensor {key!r} has incompatible shape or dtype")

    mixed: list[dict[str, torch.Tensor]] = []
    for receiver, local in enumerate(states):
        incoming = states[(receiver - 1) % len(states)]
        next_state: dict[str, torch.Tensor] = {}
        for key in keys:
            if local[key].is_floating_point() or local[key].is_complex():
                next_state[key] = (local[key] * 0.5 + incoming[key] * 0.5).detach().clone()
            else:
                # Integer buffers (e.g. batch counters) are not averaged.
                next_state[key] = local[key].detach().clone()
        mixed.append(next_state)
    return mixed


def state_payload_bytes(state: dict[str, torch.Tensor]) -> int:
    """Raw tensor-state size; excludes message headers and network framing."""
    return sum(value.numel() * value.element_size() for value in state.values())


def edge_rms_disagreement(states: list[dict[str, torch.Tensor]]) -> float:
    """Mean RMS parameter distance across directed ring edges."""
    if len(states) < 2:
        raise ValueError("at least two states are required")
    keys = list(states[0])
    total_edges = 0.0
    for source, left in enumerate(states):
        right = states[(source + 1) % len(states)]
        squared = 0.0
        count = 0
        for key in keys:
            if left[key].is_floating_point():
                delta = left[key].detach().to(torch.float64) - right[key].detach().to(torch.float64)
                squared += float(delta.square().sum().item())
                count += delta.numel()
        total_edges += (squared / count) ** 0.5 if count else 0.0
    return total_edges / len(states)


def clone_cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone()
            for name, tensor in copy.deepcopy(model.state_dict()).items()}
