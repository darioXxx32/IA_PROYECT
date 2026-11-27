import io
import unittest

import torch
from PIL import Image

from federated.edge.farm_app import predict_image_bytes


class FixedLogitModel(torch.nn.Module):
    def forward(self, inputs):
        return torch.tensor([[3.0, 1.0, 0.0]], dtype=torch.float32).repeat(inputs.shape[0], 1)


class FarmInferenceTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {"image_size": 8, "temperature": 1.0,
                         "class_names": ["healthy", "rust", "blight"],
                         "model_version": "test-model-v1"}
        buffer = io.BytesIO()
        Image.new("RGB", (12, 12), color=(80, 120, 20)).save(buffer, format="PNG")
        self.image_bytes = buffer.getvalue()

    def test_prediction_returns_ranked_labels_and_demo_disclaimer(self):
        result = predict_image_bytes(FixedLogitModel(), self.metadata, self.image_bytes)
        self.assertEqual(result["prediction"], "healthy")
        self.assertEqual(len(result["top_predictions"]), 3)
        self.assertEqual(result["model_version"], "test-model-v1")
        self.assertIn("not validated", result["disclaimer"])
        self.assertGreater(result["confidence"], result["top_predictions"][1]["probability"])

    def test_rejects_non_image_payload(self):
        with self.assertRaisesRegex(ValueError, "readable image"):
            predict_image_bytes(FixedLogitModel(), self.metadata, b"not an image")

    def test_rejects_invalid_temperature(self):
        self.metadata["temperature"] = 0
        with self.assertRaisesRegex(ValueError, "calibration temperature"):
            predict_image_bytes(FixedLogitModel(), self.metadata, self.image_bytes)


if __name__ == "__main__":
    unittest.main()
