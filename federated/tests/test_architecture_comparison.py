import unittest

import torch

from federated.analysis.architecture_comparison import compare_architecture_results


class ArchitectureComparisonTests(unittest.TestCase):
    def setUp(self):
        common = {"seed": 7, "split_seed": 5, "partition_seed": 7,
                  "rounds": 2, "local_epochs": 1, "learning_rate": 0.001}
        self.fixed = {
            "architecture": "leaf_cnn", "partition": "iid", "algorithm": "fedavg",
            "aggregation_rule": "sample_weighted", "config": common,
            "global_test": {"samples": 20, "accuracy": 0.5, "macro_f1": 0.4},
            "communication_entity_body_bytes": 300, "elapsed_seconds": 4.0,
            "rounds": [{"round": i, "model_version": i,
                        "participants": ["farm-1", "farm-2"]} for i in (1, 2)],
        }
        self.rotating = {
            "architecture": "leaf_cnn", "partition": "iid", "algorithm": "fedavg",
            "aggregation_rule": "sample_weighted", "config": common,
            "farms": ["farm-1", "farm-2"],
            "global_test": {"samples": 20, "accuracy": 0.5, "macro_f1": 0.4},
            "network_entity_body_bytes": 250, "elapsed_seconds": 5.0,
            "rounds": [{"round": 1, "model_version": 1,
                        "aggregator_id": "farm-1", "status": "committed",
                        "participants": ["farm-1", "farm-2"]},
                       {"round": 2, "model_version": 2,
                        "aggregator_id": "farm-2", "status": "committed",
                        "participants": ["farm-1", "farm-2"]}],
        }
        self.state = {"weight": torch.tensor([1.0, 2.0]),
                      "counter": torch.tensor(3, dtype=torch.int64)}

    def test_compares_matched_runs_and_reports_identical_model_state(self):
        comparison = compare_architecture_results(
            self.fixed, self.rotating, self.state, self.state)
        self.assertTrue(comparison["final_model_exact_match"])
        self.assertEqual(comparison["final_model_max_abs_difference"], 0.0)
        self.assertEqual(comparison["rotating_round_leaders"], ["farm-1", "farm-2"])
        self.assertEqual(comparison["accuracy_delta_rotating_minus_fixed"], 0.0)

    def test_rejects_incomparable_seeds_and_partition(self):
        with self.assertRaises(ValueError):
            compare_architecture_results(
                self.fixed, dict(self.rotating, partition="dirichlet_alpha_0.5"),
                self.state, self.state)
        with self.assertRaises(ValueError):
            compare_architecture_results(
                self.fixed, dict(self.rotating,
                                  config=dict(self.rotating["config"], seed=8)),
                self.state, self.state)

    def test_rejects_wrong_leader_sequence_or_missing_participant(self):
        bad = dict(self.rotating, rounds=[dict(self.rotating["rounds"][0],
                                               aggregator_id="farm-2"),
                                          self.rotating["rounds"][1]])
        with self.assertRaises(ValueError):
            compare_architecture_results(self.fixed, bad, self.state, self.state)
        bad = dict(self.rotating, rounds=[dict(self.rotating["rounds"][0],
                                               participants=["farm-1"]),
                                          self.rotating["rounds"][1]])
        with self.assertRaises(ValueError):
            compare_architecture_results(self.fixed, bad, self.state, self.state)

    def test_reports_model_difference_without_mislabeling_the_runs(self):
        different = {"weight": torch.tensor([1.0, 2.01]),
                     "counter": torch.tensor(3, dtype=torch.int64)}
        comparison = compare_architecture_results(
            self.fixed, self.rotating, self.state, different)
        self.assertFalse(comparison["final_model_exact_match"])
        self.assertAlmostEqual(comparison["final_model_max_abs_difference"], 0.01)


if __name__ == "__main__":
    unittest.main()
