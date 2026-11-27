import unittest

from federated.communication.rotating.rotating_protocol import (
    select_aggregator,
    validate_round_command,
    validate_version_commit,
)


class RotatingProtocolTests(unittest.TestCase):
    def setUp(self):
        self.farms = ["farm-1", "farm-2", "farm-3"]

    def test_round_robin_leader_is_deterministic_and_wraps(self):
        self.assertEqual(
            [select_aggregator(self.farms, number) for number in range(1, 8)],
            ["farm-1", "farm-2", "farm-3", "farm-1", "farm-2", "farm-3", "farm-1"],
        )

    def test_leader_selection_rejects_invalid_roster_or_round(self):
        for farms, round_number in (([], 1), (["farm-1", "farm-1"], 1),
                                    (["farm-1", ""], 1), (self.farms, 0),
                                    (self.farms, True)):
            with self.subTest(farms=farms, round_number=round_number):
                with self.assertRaises(ValueError):
                    select_aggregator(farms, round_number)

    def test_round_command_requires_the_selected_node_and_next_version(self):
        command = {"schema_version": 1, "message_type": "aggregate_round",
                   "run_id": "run-1", "round": 2, "model_version": 1,
                   "aggregator_id": "farm-2", "sender_id": "farm-1",
                   "farms": self.farms}
        validate_round_command(command, farm_id="farm-2", farms=self.farms,
                               last_committed_round=1)
        with self.assertRaises(ValueError):
            validate_round_command(command, farm_id="farm-1", farms=self.farms,
                                   last_committed_round=1)
        with self.assertRaises(ValueError):
            validate_round_command(dict(command, model_version=0), farm_id="farm-2",
                                   farms=self.farms, last_committed_round=1)
        with self.assertRaises(ValueError):
            validate_round_command(dict(command, round=3, model_version=2),
                                   farm_id="farm-2", farms=self.farms,
                                   last_committed_round=1)
        with self.assertRaises(ValueError):
            validate_round_command(dict(command, sender_id="farm-3"),
                                   farm_id="farm-2", farms=self.farms,
                                   last_committed_round=1)

    def test_version_commit_is_sequential_and_identical_replay_is_idempotent(self):
        commit = {"schema_version": 1, "message_type": "round_commit",
                  "run_id": "run-1", "round": 1, "model_version": 1,
                  "aggregator_id": "farm-1", "sender_id": "farm-1",
                  "farms": self.farms,
                  "model_digest": "sha256:abc"}
        self.assertTrue(validate_version_commit(
            commit, farm_id="farm-2", farms=self.farms, last_committed_round=0))
        self.assertFalse(validate_version_commit(
            commit, farm_id="farm-2", farms=self.farms, last_committed_round=1,
            last_commit_digest="sha256:abc"))
        with self.assertRaises(ValueError):
            validate_version_commit(
                dict(commit, model_digest="sha256:other"), farm_id="farm-2",
                farms=self.farms, last_committed_round=1,
                last_commit_digest="sha256:abc")
        with self.assertRaises(ValueError):
            validate_version_commit(
                dict(commit, round=3, model_version=3), farm_id="farm-2",
                farms=self.farms, last_committed_round=1)


if __name__ == "__main__":
    unittest.main()
