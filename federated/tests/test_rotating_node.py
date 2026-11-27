import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import torch

from federated.communication.rotating.rotating_node import RotatingFarmRuntime, make_handler
from federated.communication.serialization import decode_state, encode_state


class FakeRotatingRuntime:
    farm_id = "farm-1"
    farms = ["farm-1", "farm-2", "farm-3"]
    partition_name = "iid"
    architecture = "leaf_cnn"
    sample_count = 10

    def health(self):
        return {"status": "ready", "farm_id": self.farm_id,
                "farms": self.farms, "partition": self.partition_name,
                "architecture": self.architecture,
                "local_train_samples": self.sample_count,
                "role": "farm_and_round_robin_aggregator"}

    def fit(self, body):
        metadata, state = decode_state(body)
        metadata.update(message_type="fit_result", sample_count=10,
                        training_loss=0.25, training_seconds=0.1)
        return encode_state(metadata, state)

    def commit(self, metadata):
        return {"status": "committed", "farm_id": self.farm_id,
                "run_id": metadata["run_id"], "model_version": metadata["model_version"],
                "model_digest": metadata["model_digest"]}

    def aggregate_round(self, body):
        metadata, state = decode_state(body)
        return {"status": "complete", "round": metadata["round"],
                "aggregator_id": self.farm_id, "state_keys": sorted(state)}

    def events(self, run_id):
        return [{"run_id": run_id, "round": 1, "aggregator_id": self.farm_id}]

    def model(self, run_id):
        return encode_state({"run_id": run_id, "model_version": 1},
                            {"weight": torch.tensor([1.0, 2.0])})


class RotatingNodeEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeRotatingRuntime()))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_health_includes_roster_and_farm_role(self):
        with urlopen(self.base_url + "/health", timeout=2) as response:
            payload = json.loads(response.read())
        self.assertEqual(payload["farm_id"], "farm-1")
        self.assertEqual(payload["farms"], ["farm-1", "farm-2", "farm-3"])

    def test_fit_endpoint_remains_available_on_rotating_node(self):
        command = {"schema_version": 1, "message_type": "fit_instruction",
                   "run_id": "run-1", "round": 1, "model_version": 0,
                   "farm_id": "farm-1"}
        request = Request(self.base_url + "/fit", data=encode_state(
            command, {"weight": torch.tensor([2.0])}), method="POST")
        with urlopen(request, timeout=2) as response:
            metadata, state = decode_state(response.read())
        self.assertEqual(metadata["message_type"], "fit_result")
        self.assertTrue(torch.equal(state["weight"], torch.tensor([2.0])))

    def test_aggregate_commit_events_and_model_routes(self):
        command = {"schema_version": 1, "message_type": "aggregate_round",
                   "run_id": "run-2", "round": 1, "model_version": 0}
        request = Request(self.base_url + "/aggregate-round", data=encode_state(
            command, {"weight": torch.tensor([0.0])}), method="POST")
        with urlopen(request, timeout=2) as response:
            self.assertEqual(json.loads(response.read())["status"], "complete")

        commit = {"schema_version": 1, "message_type": "round_commit",
                  "run_id": "run-2", "model_version": 1, "round": 1,
                  "model_digest": "sha256:abc"}
        request = Request(self.base_url + "/commit", data=json.dumps(commit).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=2) as response:
            self.assertEqual(json.loads(response.read())["status"], "committed")

        with urlopen(self.base_url + "/events?run_id=run-2", timeout=2) as response:
            self.assertEqual(json.loads(response.read())["events"][0]["round"], 1)
        with urlopen(self.base_url + "/model?run_id=run-2", timeout=2) as response:
            metadata, state = decode_state(response.read())
        self.assertEqual(metadata["model_version"], 1)
        self.assertEqual(state["weight"].tolist(), [1.0, 2.0])

    def test_model_endpoint_refuses_a_stale_snapshot_after_later_commit(self):
        runtime = object.__new__(RotatingFarmRuntime)
        runtime.farm_id = "farm-1"
        runtime.global_state = {"run-3": {"weight": torch.tensor([1.0])}}
        runtime.global_model_version = {"run-3": 1}
        runtime.committed_round = {"run-3": 2}
        with self.assertRaises(ValueError):
            runtime.model("run-3")


if __name__ == "__main__":
    unittest.main()
