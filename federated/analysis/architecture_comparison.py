"""Validation and reporting helpers for fixed versus rotating aggregation runs."""
from __future__ import annotations

import math

import torch

from federated.communication.rotating.rotating_protocol import select_aggregator


MATCHED_CONFIG_KEYS = (
    "seed", "split_seed", "partition_seed", "rounds", "local_epochs",
    "learning_rate", "fedprox_mu", "image_size", "batch_size",
    "max_train_per_class", "max_validation_per_class", "max_test_per_class",
    "optimizer", "device", "torch_threads", "num_clients",
    "validation_fraction", "test_fraction", "dirichlet_alpha",
)


def _max_state_difference(fixed_state: dict[str, torch.Tensor],
                          rotating_state: dict[str, torch.Tensor]) -> tuple[float, bool]:
    if list(fixed_state) != list(rotating_state):
        raise ValueError("fixed and rotating model states have different ordered keys")
    max_difference = 0.0
    exact_match = True
    for key, fixed in fixed_state.items():
        rotating = rotating_state[key]
        if fixed.shape != rotating.shape or fixed.dtype != rotating.dtype:
            raise ValueError(f"model-state tensor {key!r} differs in shape or dtype")
        fixed = fixed.detach().cpu()
        rotating = rotating.detach().cpu()
        if fixed.is_floating_point():
            difference = float((fixed - rotating).abs().max().item()) if fixed.numel() else 0.0
            if not math.isfinite(difference):
                raise ValueError(f"model-state tensor {key!r} has non-finite difference")
            max_difference = max(max_difference, difference)
            exact_match = exact_match and torch.equal(fixed, rotating)
        else:
            exact_match = exact_match and torch.equal(fixed, rotating)
            if not torch.equal(fixed, rotating):
                max_difference = max(max_difference, 1.0)
    return max_difference, exact_match


def compare_architecture_results(fixed: dict, rotating: dict,
                                 fixed_state: dict[str, torch.Tensor],
                                 rotating_state: dict[str, torch.Tensor]) -> dict:
    """Check paired experimental controls and summarize architecture outcomes."""
    identity_keys = ("architecture", "partition", "algorithm", "aggregation_rule")
    for key in identity_keys:
        if fixed.get(key) != rotating.get(key):
            raise ValueError(f"runs differ in {key}")
    fixed_config = fixed.get("config", {})
    rotating_config = rotating.get("config", {})
    for key in MATCHED_CONFIG_KEYS:
        if fixed_config.get(key) != rotating_config.get(key):
            raise ValueError(f"runs differ in configured {key}")
    farms = rotating.get("farms")
    if not isinstance(farms, list) or len(farms) < 2 or len(set(farms)) != len(farms):
        raise ValueError("rotating result has an invalid farm roster")
    fixed_rounds = fixed.get("rounds", [])
    rotating_rounds = rotating.get("rounds", [])
    if not fixed_rounds or len(fixed_rounds) != len(rotating_rounds):
        raise ValueError("runs do not have the same non-zero number of rounds")
    if len(rotating_rounds) != rotating_config.get("rounds"):
        raise ValueError("rotating result is incomplete")
    for number, (fixed_row, rotating_row) in enumerate(zip(fixed_rounds, rotating_rounds), start=1):
        if fixed_row.get("round") != number or fixed_row.get("model_version") != number:
            raise ValueError(f"fixed-coordinator run has invalid model version at round {number}")
        if rotating_row.get("round") != number or rotating_row.get("model_version") != number:
            raise ValueError(f"rotating run has invalid model version at round {number}")
        if fixed_row.get("participants") != sorted(farms):
            raise ValueError(f"fixed-coordinator round {number} did not include every farm")
        if rotating_row.get("participants") != farms:
            raise ValueError(f"rotating round {number} did not include every farm")
        if fixed_row.get("sample_count") != rotating_row.get("sample_count"):
            raise ValueError(f"round {number} uses different total training sample counts")
        expected_leader = select_aggregator(farms, number)
        if rotating_row.get("aggregator_id") != expected_leader:
            raise ValueError(f"rotating round {number} was not led by {expected_leader}")
        if rotating_row.get("status") != "committed":
            raise ValueError(f"rotating round {number} was not committed")
    if fixed["global_test"].get("samples") != rotating["global_test"].get("samples"):
        raise ValueError("runs evaluated on different test sample counts")
    max_difference, exact_match = _max_state_difference(fixed_state, rotating_state)
    fixed_accuracy = fixed["global_test"]["accuracy"]
    rotating_accuracy = rotating["global_test"]["accuracy"]
    fixed_macro_f1 = fixed["global_test"]["macro_f1"]
    rotating_macro_f1 = rotating["global_test"]["macro_f1"]
    return {
        "fixed_run_id": fixed.get("run_id"),
        "rotating_run_id": rotating.get("run_id"),
        "architecture": fixed["architecture"], "partition": fixed["partition"],
        "algorithm": fixed["algorithm"], "aggregation_rule": fixed["aggregation_rule"],
        "rounds": len(fixed_rounds), "farms": farms,
        "rotating_round_leaders": [row["aggregator_id"] for row in rotating_rounds],
        "test_samples": fixed["global_test"]["samples"],
        "fixed_accuracy": fixed_accuracy, "rotating_accuracy": rotating_accuracy,
        "accuracy_delta_rotating_minus_fixed": rotating_accuracy - fixed_accuracy,
        "fixed_macro_f1": fixed_macro_f1, "rotating_macro_f1": rotating_macro_f1,
        "macro_f1_delta_rotating_minus_fixed": rotating_macro_f1 - fixed_macro_f1,
        "fixed_http_entity_body_bytes": fixed["communication_entity_body_bytes"],
        "rotating_peer_http_entity_body_bytes": rotating["network_entity_body_bytes"],
        "fixed_elapsed_seconds": fixed["elapsed_seconds"],
        "rotating_elapsed_seconds": rotating["elapsed_seconds"],
        "final_model_max_abs_difference": max_difference,
        "final_model_exact_match": exact_match,
        "matched_config": {key: fixed_config.get(key) for key in MATCHED_CONFIG_KEYS},
    }
