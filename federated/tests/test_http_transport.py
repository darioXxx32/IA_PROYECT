import unittest
import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import torch

from federated.communication.http.http_protocol import validate_fit_instruction, validate_fit_result
from federated.communication.http.http_coordinator import parse_worker, request_fit, verify_model_state
from federated.communication.http.http_worker import make_handler
from federated.communication.serialization import decode_state, encode_state


class HttpProtocolTests(unittest.TestCase):
    def setUp(self):
        self.instruction = {
            "schema_version": 1,
            "message_type": "fit_instruction",
            "run_id": "run-1",
            "round": 1,
            "model_version": 0,
            "farm_id": "farm-1",
            "partition": "dirichlet_alpha_0.5",
            "architecture": "leaf_cnn",
            "algorithm": "fedavg",
            "aggregation_rule": "sample_weighted",
            "local_epochs": 1,
            "learning_rate": 0.001,
            "mu": 0.01,
        }

    def test_accepts_next_round_instruction_for_this_farm(self):
        validate_fit_instruction(self.instruction, farm_id="farm-1",
                                 partition="dirichlet_alpha_0.5",
                                 architecture="leaf_cnn", last_completed_round=0)

    def test_rejects_wrong_farm_and_stale_round(self):
        with self.assertRaises(ValueError):
            validate_fit_instruction(self.instruction, farm_id="farm-2",
                                     partition="dirichlet_alpha_0.5",
                                     architecture="leaf_cnn", last_completed_round=0)
        stale = dict(self.instruction, round=2, model_version=0)
        with self.assertRaises(ValueError):
            validate_fit_instruction(stale, farm_id="farm-1",
                                     partition="dirichlet_alpha_0.5",
                                     architecture="leaf_cnn", last_completed_round=0)

    def test_rejects_incompatible_architecture_and_nonfinite_learning_rate(self):
        with self.assertRaises(ValueError):
            validate_fit_instruction(self.instruction, farm_id="farm-1",
                                     partition="dirichlet_alpha_0.5",
                                     architecture="leaf_cnn_wide", last_completed_round=0)
        invalid = dict(self.instruction, learning_rate=float("nan"))
        with self.assertRaises(ValueError):
            validate_fit_instruction(invalid, farm_id="farm-1",
                                     partition="dirichlet_alpha_0.5",
                                     architecture="leaf_cnn", last_completed_round=0)

    def test_accepts_fit_result_only_when_round_identity_matches(self):
        result = {"schema_version": 1, "message_type": "fit_result", "run_id": "run-1",
                  "round": 1, "model_version": 0, "farm_id": "farm-1",
                  "architecture": "leaf_cnn", "aggregation_rule": "sample_weighted",
                  "sample_count": 12, "training_loss": 1.2}
        validate_fit_result(result, run_id="run-1", round_number=1,
                            model_version=0, farm_id="farm-1",
                            architecture="leaf_cnn", aggregation_rule="sample_weighted")
        with self.assertRaises(ValueError):
            validate_fit_result(dict(result, round=2), run_id="run-1", round_number=1,
                                model_version=0, farm_id="farm-1",
                                architecture="leaf_cnn", aggregation_rule="sample_weighted")


class HttpWorkerEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class EchoRuntime:
            farm_id = "farm-1"
            partition_name = "iid"
            architecture = "leaf_cnn"
            sample_count = 7

            def fit(self, body):
                metadata, state = decode_state(body)
                metadata.update(message_type="fit_result", sample_count=self.sample_count,
                                training_loss=0.5)
                return encode_state(metadata, state)

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(EchoRuntime()))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_health_endpoint_reports_farm_and_sample_count(self):
        with urlopen(self.base_url + "/health", timeout=2) as response:
            payload = json.loads(response.read())
        self.assertEqual(payload["farm_id"], "farm-1")
        self.assertEqual(payload["local_train_samples"], 7)

    def test_fit_endpoint_transports_model_state_in_http_body(self):
        instruction = {"schema_version": 1, "message_type": "fit_instruction",
                       "run_id": "run-2", "round": 1, "model_version": 0,
                       "farm_id": "farm-1"}
        state = {"weight": torch.tensor([1.0, 2.0])}
        request = Request(self.base_url + "/fit", data=encode_state(instruction, state),
                          headers={"Content-Type": "application/vnd.numpy.npz+json"}, method="POST")
        with urlopen(request, timeout=2) as response:
            metadata, received = decode_state(response.read())
        self.assertEqual(metadata["message_type"], "fit_result")
        self.assertEqual(metadata["sample_count"], 7)
        self.assertTrue(torch.equal(received["weight"], state["weight"]))

    def test_fit_endpoint_rejects_malformed_serialized_body(self):
        request = Request(self.base_url + "/fit", data=b"bad", method="POST")
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=2)
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()


class HttpCoordinatorHelperTests(unittest.TestCase):
    def test_worker_address_parser_requires_http_url(self):
        self.assertEqual(parse_worker("farm-2=http://127.0.0.1:8872"),
                         ("farm-2", "http://127.0.0.1:8872"))
        with self.assertRaises(ValueError):
            parse_worker("farm-2=127.0.0.1:8872")

    def test_request_fit_propagates_timeout_as_round_failure(self):
        with patch("federated.communication.http.http_coordinator.urlopen", side_effect=TimeoutError("late")):
            with self.assertRaises(TimeoutError):
                request_fit("http://127.0.0.1:8872", b"message", 0.01)

    def test_model_state_validator_rejects_wrong_tensor_shape(self):
        with self.assertRaises(ValueError):
            verify_model_state({"weight": torch.zeros(3)},
                               {"weight": torch.zeros(2)}, "farm-1")


if __name__ == "__main__":
    unittest.main()
