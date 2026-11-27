"""Checks for the repeated-seed matrix helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from federated.experiments.run_replicates import build_config
from federated.analysis.summarize_replicates import partition_diagnostics


class ReplicatePlanTests(unittest.TestCase):
    def test_replicate_changes_training_and_partition_seeds_but_keeps_holdout(self):
        base = {"seed": 1, "split_seed": 7, "partition_seed": 1,
                "rounds": 20, "fedprox_mu": 0.01, "output_dir": "old",
                "models": ["centralized", "fedavg", "fedprox"]}
        result = build_config(base, partition="iid", seed=23,
                              output_dir=Path("result"), mu=0.1)
        self.assertEqual(result["split_seed"], 7)
        self.assertEqual(result["seed"], 23)
        self.assertEqual(result["partition_seed"], 23)
        self.assertEqual(result["partition"], "iid")
        self.assertEqual(result["fedprox_mu_values"], [0.1])
        self.assertEqual(result["models"], ["fedavg", "fedprox"])

    def test_iid_partition_diagnostic_is_balanced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partition.json"
            classes = ["healthy", "disease"]
            clients = []
            for index in range(3):
                clients.append({"class_counts": {"healthy": 10, "disease": 10}})
            path.write_text(json.dumps({"clients": clients}), encoding="utf-8")
            result = partition_diagnostics(path, classes)
        self.assertEqual(result["sample_counts"], [20, 20, 20])
        self.assertAlmostEqual(result["mean_pairwise_jensen_shannon_bits"], 0.0)
        self.assertAlmostEqual(result["mean_normalized_client_entropy"], 1.0)

    def test_label_skew_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partition.json"
            path.write_text(json.dumps({"clients": [
                {"class_counts": {"healthy": 19, "disease": 1}},
                {"class_counts": {"healthy": 1, "disease": 19}},
            ]}), encoding="utf-8")
            result = partition_diagnostics(path, ["healthy", "disease"])
        self.assertGreater(result["mean_pairwise_jensen_shannon_bits"], 0.0)
        self.assertLess(result["mean_normalized_client_entropy"], 1.0)


if __name__ == "__main__":
    unittest.main()
