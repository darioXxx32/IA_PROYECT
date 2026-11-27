import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from federated.communication.http.http_worker import make_handler as make_fixed_worker_handler
from federated.communication.rotating.rotating_node import make_handler as make_rotating_node_handler
from federated.communication.serialization import encode_state


class DropoutHandlerTests(unittest.TestCase):
    def post_round_request(self, handler_factory, round_number, endpoint="/fit"):
        runtime = FakeFarmRuntime()
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_factory(runtime))
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        message_type = "fit_instruction" if endpoint == "/fit" else "aggregate_round"
        message = encode_state({"schema_version": 1, "message_type": message_type,
                                "run_id": "dropout-test", "round": round_number,
                                "model_version": round_number - 1, "farm_id": "farm-3"},
                               {"weight": torch.zeros(1)})
        request = Request(f"http://127.0.0.1:{server.server_port}{endpoint}", data=message,
                          headers={"Content-Type": "application/vnd.numpy.npz+json"},
                          method="POST")
        try:
            try:
                with urlopen(request, timeout=2) as response:
                    status = response.status
            except HTTPError as error:
                status = error.code
                error.close()
            serving.join(timeout=2)
            stopped_by_handler = not serving.is_alive()
            return runtime, server, serving, status, stopped_by_handler
        finally:
            if serving.is_alive():
                server.shutdown()
                serving.join(timeout=2)
            server.server_close()

    def test_fixed_worker_stops_on_the_configured_fit_round(self):
        runtime, _server, _serving, status, stopped = self.post_round_request(make_fixed_worker_handler, 2)
        self.assertEqual(status, 503)
        self.assertEqual(runtime.fit_calls, 0)
        self.assertTrue(stopped)

    def test_rotating_node_stops_on_the_configured_fit_round(self):
        runtime, _server, _serving, status, stopped = self.post_round_request(make_rotating_node_handler, 2)
        self.assertEqual(status, 503)
        self.assertEqual(runtime.fit_calls, 0)
        self.assertTrue(stopped)

    def test_rotating_node_stops_when_it_leads_the_configured_round(self):
        runtime, _server, _serving, status, stopped = self.post_round_request(
            make_rotating_node_handler, 2, "/aggregate-round")
        self.assertEqual(status, 503)
        self.assertEqual(runtime.fit_calls, 0)
        self.assertTrue(stopped)

    def test_non_target_round_is_processed_normally(self):
        runtime, _server, _serving, status, stopped = self.post_round_request(make_fixed_worker_handler, 1)
        self.assertEqual(status, 200)
        self.assertEqual(runtime.fit_calls, 1)
        self.assertFalse(stopped)


class FakeFarmRuntime:
    farm_id = "farm-3"
    dropout_plan = {"farm_id": "farm-3", "round": 2}

    def __init__(self):
        self.fit_calls = 0

    def fit(self, _body):
        self.fit_calls += 1
        return encode_state({"schema_version": 1, "message_type": "fit_result"},
                            {"weight": torch.zeros(1)})


if __name__ == "__main__":
    unittest.main()
