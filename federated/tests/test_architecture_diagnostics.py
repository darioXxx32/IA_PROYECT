import csv
import json
import tempfile
import unittest
from pathlib import Path

from federated.analysis.summarize_architecture_diagnostics import summarize


class ArchitectureDiagnosticsTests(unittest.TestCase):
    def test_summarizes_saved_pairs_and_checks_matching_final_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = root / "matrix"
            data_dir = root / "prepared" / "data"
            matrix.mkdir()
            data_dir.mkdir(parents=True)
            (data_dir / "summary.json").write_text(json.dumps(
                {"classes": ["healthy", "disease"]}), encoding="utf-8")
            rows = []
            for seed, accuracies in ((1, [0.4, 0.5, 0.7]), (2, [0.3, 0.5, 0.6])):
                run_dir = root / f"run-{seed}"
                run_dir.mkdir()
                result = {
                    "config": {"output_dir": str(root / "prepared")},
                    "global_test": {"accuracy": 0.5 + seed / 100,
                                    "macro_f1": 0.4, "per_class_recall": [0.5, 0.25],
                                    "per_class_support": [4, 4]},
                    "rounds": [{"validation": {"accuracy": value}}
                               for value in accuracies],
                    "per_farm_test": {"farm-1": {"samples": 8,
                        "accuracy": 0.5 + seed / 100, "macro_f1": 0.4}},
                }
                fixed_path, rotating_path = run_dir / "fixed.json", run_dir / "rotating.json"
                fixed_path.write_text(json.dumps(result), encoding="utf-8")
                rotating_path.write_text(json.dumps(result), encoding="utf-8")
                comparison_path = run_dir / "comparison.json"
                comparison_path.write_text(json.dumps({
                    "final_model_exact_match": True,
                    "fixed_result": str(fixed_path),
                    "rotating_result": str(rotating_path),
                }), encoding="utf-8")
                rows.append({"partition": "iid", "seed": str(seed),
                             "comparison_file": str(comparison_path)})
            with (matrix / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["partition", "seed", "comparison_file"])
                writer.writeheader()
                writer.writerows(rows)

            summary = summarize(matrix)

        self.assertEqual(summary["pair_count"], 2)
        healthy = next(row for row in summary["per_class_recall"]["iid"]
                       if row["class_index"] == 0)
        self.assertEqual(healthy["fixed"]["mean"], 0.5)
        self.assertEqual(healthy["rotating"]["mean"], 0.5)
        self.assertAlmostEqual(summary["round_stability"]["iid"]["fixed"]["mean"], 0.05)
        farm = summary["per_farm_test"]["iid"]["farm-1"]
        self.assertEqual(farm["test_samples_per_seed"]["min"], 8)
        self.assertEqual(farm["test_samples_per_seed"]["max"], 8)

    def test_rejects_a_pair_with_different_final_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = root / "matrix"
            matrix.mkdir()
            comparison = root / "comparison.json"
            comparison.write_text(json.dumps({"final_model_exact_match": False}), encoding="utf-8")
            with (matrix / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["partition", "seed", "comparison_file"])
                writer.writeheader()
                writer.writerow({"partition": "iid", "seed": "1",
                                 "comparison_file": str(comparison)})
            with self.assertRaisesRegex(ValueError, "final models differ"):
                summarize(matrix)


if __name__ == "__main__":
    unittest.main()
