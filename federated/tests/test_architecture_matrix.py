import unittest

from federated.experiments.run_architecture_matrix import summarize


class ArchitectureMatrixSummaryTests(unittest.TestCase):
    def test_summary_reports_mean_population_spread_and_range(self):
        result = summarize([{"metric": 0.2}, {"metric": 0.4}, {"metric": 0.6}], "metric")
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 0.4)
        self.assertAlmostEqual(result["population_sd"], 0.163299316)
        self.assertAlmostEqual(result["min"], 0.2)
        self.assertAlmostEqual(result["max"], 0.6)

    def test_empty_summary_has_null_statistics(self):
        result = summarize([], "metric")
        self.assertEqual(result, {"n": 0, "mean": None, "population_sd": None,
                                  "min": None, "max": None})


if __name__ == "__main__":
    unittest.main()
