import json
import tempfile
import unittest
from pathlib import Path

from federated.analysis.centralized_comparison import (
    assert_manifests_match, build_repeated_training_rows, build_three_way_rows,
    normalize_centralized_config,
)
from federated.experiments.run_centralized_matrix import comparison_csv_fields


class CentralizedComparisonTests(unittest.TestCase):
    def test_architecture_summary_csv_has_unique_columns(self):
        fields = comparison_csv_fields()
        self.assertEqual(len(fields), len(set(fields)))

    def test_central_config_keeps_matrix_budget_and_selects_pooled_model(self):
        base = {"seed": 7, "split_seed": 11, "rounds": 4, "local_epochs": 2,
                "models": ["fedavg"], "partition": "dirichlet_alpha_0.5"}
        with tempfile.TemporaryDirectory() as directory:
            config = normalize_centralized_config(base, Path(directory), "central-seed-7")
        self.assertEqual(config["models"], ["centralized"])
        self.assertEqual(config["partition"], "iid")
        self.assertEqual(config["rounds"] * config["local_epochs"], 8)
        self.assertEqual(config["split_seed"], 11)
        self.assertEqual(config["output_dir"], directory)

    def test_manifest_mismatch_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference"
            candidate = Path(directory) / "candidate"
            reference.mkdir()
            candidate.mkdir()
            for split in ("train", "validation", "test"):
                (reference / f"{split}.json").write_text(json.dumps([{"path": "a.jpg"}]))
                (candidate / f"{split}.json").write_text(json.dumps([{"path": "a.jpg"}]))
            assert_manifests_match(candidate, reference)
            (candidate / "test.json").write_text(json.dumps([{"path": "b.jpg"}]))
            with self.assertRaisesRegex(ValueError, "test.json"):
                assert_manifests_match(candidate, reference)

    def test_three_way_rows_pair_central_metrics_by_seed(self):
        matrix_rows = [{"seed": 7, "partition": "dirichlet_alpha_0.5", "test_samples": 8,
                        "fixed_accuracy": 0.2, "fixed_macro_f1": 0.1,
                        "rotating_accuracy": 0.3, "rotating_macro_f1": 0.2}]
        central = {7: {"global_test": {"accuracy": 0.25, "macro_f1": 0.15,
                                        "samples": 8}}}
        rows = build_three_way_rows(matrix_rows, central)
        self.assertEqual(rows[0]["central_accuracy"], 0.25)
        self.assertAlmostEqual(rows[0]["central_minus_fixed_accuracy"], 0.05)
        self.assertAlmostEqual(rows[0]["rotating_minus_fixed_macro_f1"], 0.1)

    def test_three_way_rows_reject_test_split_size_mismatch(self):
        matrix_rows = [{"seed": 7, "partition": "iid", "test_samples": 8,
                        "fixed_accuracy": 0.2, "fixed_macro_f1": 0.1,
                        "rotating_accuracy": 0.2, "rotating_macro_f1": 0.1}]
        central = {7: {"global_test": {"accuracy": 0.2, "macro_f1": 0.1,
                                        "samples": 9}}}
        with self.assertRaisesRegex(ValueError, "test sample count"):
            build_three_way_rows(matrix_rows, central)

    def test_repeated_training_rows_pair_three_methods_by_seed_partition(self):
        summary = {"plan": {"seeds": [7], "partitions": ["iid"], "fedprox_mu": 0.01},
                   "runs": [
                       {"seed": 7, "partition": "iid", "method": "fedavg", "samples": 12,
                        "accuracy": 0.3, "macro_f1": 0.2},
                       {"seed": 7, "partition": "iid", "method": "fedprox_mu_0.01", "samples": 12,
                        "accuracy": 0.25, "macro_f1": 0.15}]}
        central = {7: {"global_test": {"samples": 12, "accuracy": 0.4, "macro_f1": 0.3}}}
        rows = build_repeated_training_rows(summary, central)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["central_minus_fedavg_accuracy"], 0.1)
        self.assertAlmostEqual(rows[0]["fedprox_minus_fedavg_macro_f1"], -0.05)

    def test_repeated_training_rows_reject_incomplete_seed_pair(self):
        summary = {"plan": {"seeds": [7], "partitions": ["iid"], "fedprox_mu": 0.01},
                   "runs": [{"seed": 7, "partition": "iid", "method": "fedavg", "samples": 12,
                             "accuracy": 0.3, "macro_f1": 0.2}]}
        central = {7: {"global_test": {"samples": 12, "accuracy": 0.4, "macro_f1": 0.3}}}
        with self.assertRaisesRegex(ValueError, "incomplete FedAvg/FedProx"):
            build_repeated_training_rows(summary, central)


if __name__ == "__main__":
    unittest.main()
