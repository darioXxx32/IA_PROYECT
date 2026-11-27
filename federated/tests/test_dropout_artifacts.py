import unittest

from federated.experiments.dropout_evidence import (
    build_dropout_artifact,
    render_dropout_report,
    validate_dropout_pair,
)


class DropoutArtifactTests(unittest.TestCase):
    def test_artifact_records_committed_round_and_aborted_next_round(self):
        artifact = build_dropout_artifact(
            architecture="fixed", run_id="run-1", partition="dirichlet_alpha_0.5",
            algorithm="fedavg", aggregation_rule="sample_weighted",
            farms=["farm-1", "farm-2", "farm-3"],
            completed_rounds=[{"round": 1, "status": "complete", "model_version": 1,
                               "participants": ["farm-1", "farm-2", "farm-3"]}],
            failed_round=2, failed_farm="farm-3", last_committed_model_version=1,
            error="farm-3 returned HTTP 503", config={"seed": 17})

        self.assertEqual(artifact["status"], "aborted")
        self.assertEqual(artifact["last_committed_model_version"], 1)
        self.assertEqual([row["status"] for row in artifact["rounds"]],
                         ["complete", "aborted"])
        self.assertEqual(artifact["rounds"][1]["participants"], ["farm-1", "farm-2"])
        self.assertEqual(artifact["rounds"][1]["failed_farm"], "farm-3")
        rotating = build_dropout_artifact(
            architecture="rotating", run_id="run-r", partition="dirichlet_alpha_0.5",
            algorithm="fedavg", aggregation_rule="sample_weighted",
            farms=["farm-1", "farm-2", "farm-3"],
            completed_rounds=[{"round": 1, "status": "committed", "model_version": 1}],
            failed_round=2, failed_farm="farm-3", last_committed_model_version=1,
            error="503", config={})
        self.assertEqual(rotating["rounds"][1]["aggregator_id"], "farm-2")

    def test_pair_requires_same_failure_and_last_committed_version(self):
        common = dict(partition="dirichlet_alpha_0.5", algorithm="fedavg",
                      aggregation_rule="sample_weighted", farms=["farm-1", "farm-2", "farm-3"],
                      completed_rounds=[{"round": 1, "status": "complete", "model_version": 1,
                                         "participants": ["farm-1", "farm-2", "farm-3"]}],
                      failed_round=2, failed_farm="farm-3", last_committed_model_version=1,
                      error="503", config={"seed": 17})
        fixed = build_dropout_artifact(architecture="fixed", run_id="f", **common)
        rotating = build_dropout_artifact(architecture="rotating", run_id="r", **common)
        self.assertTrue(validate_dropout_pair(fixed, rotating)["matched"])
        rotating["last_committed_model_version"] = 2
        self.assertFalse(validate_dropout_pair(fixed, rotating)["matched"])

    def test_report_uses_configured_failure_round_and_committed_version(self):
        for failed_round in (1, 3):
            with self.subTest(failed_round=failed_round):
                prior_rounds = [
                    {"round": index, "model_version": index, "status": "committed"}
                    for index in range(1, failed_round)
                ]
                artifact = build_dropout_artifact(
                    architecture="rotating", run_id="run-r", partition="iid",
                    algorithm="fedavg", aggregation_rule="sample_weighted",
                    farms=["farm-1", "farm-2", "farm-3"],
                    completed_rounds=prior_rounds, failed_round=failed_round,
                    failed_farm="farm-3", last_committed_model_version=failed_round - 1,
                    error="HTTP 503", config={})
                report = render_dropout_report([artifact])
                self.assertIn(
                    f"| Rotating | farm-3 | {failed_round} | {failed_round - 1} | HTTP 503 |",
                    report)


if __name__ == "__main__":
    unittest.main()
