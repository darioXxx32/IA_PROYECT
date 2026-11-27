"""Local-only, research demonstration for leaf-image model inference."""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from federated.learning.model import build_model


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PACKAGE_ROOT / "farm_app_web"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def load_package(package_dir: Path) -> tuple[torch.nn.Module, dict]:
    metadata = json.loads((package_dir / "metadata.json").read_text(encoding="utf-8"))
    model_path = package_dir / "model.pt"
    expected_hash = metadata.get("model_sha256")
    if expected_hash:
        import hashlib
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("model checksum does not match package metadata")
    classes = metadata.get("class_names")
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError("model package must include an ordered class_names list")
    model = build_model(metadata["architecture"], len(classes))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, metadata


def predict_image_bytes(model: torch.nn.Module, metadata: dict, image_bytes: bytes) -> dict:
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("image is empty or larger than 8 MiB")
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image = image.convert("RGB").resize(
                (int(metadata["image_size"]), int(metadata["image_size"])), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("upload a readable image file") from exc
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().unsqueeze(0)
    temperature = float(metadata.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("model package has an invalid calibration temperature")
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor)[0] / temperature, dim=0)
    values, indices = torch.topk(probabilities, k=min(3, len(metadata["class_names"])))
    top = [{"class_name": metadata["class_names"][int(index)],
            "probability": float(value)} for value, index in zip(values, indices)]
    return {"model_version": metadata.get("model_version", "unknown"),
            "prediction": top[0]["class_name"], "confidence": top[0]["probability"],
            "top_predictions": top,
            "disclaimer": "Research demonstration only. Predictions are not validated for diagnosis or treatment."}


class FarmAppServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(model: torch.nn.Module, metadata: dict):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FarmInferenceDemo/1.0"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: dict) -> None:
            self._send(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/api/status":
                self._json(200, {"model_version": metadata.get("model_version"),
                                 "architecture": metadata.get("architecture"),
                                 "class_count": len(metadata["class_names"]),
                                 "test_metrics": metadata.get("held_out_test", {}),
                                 "validation_calibration": metadata.get("validation_calibration", {}),
                                 "status": metadata.get("status")})
                return
            asset = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                "/sample-leaf.jpg": ("sample-leaf.jpg", "image/jpeg"),
            }.get(self.path)
            if asset is None:
                self._json(404, {"error": "not found"})
                return
            filename, content_type = asset
            self._send(200, (WEB_ROOT / filename).read_bytes(), content_type)

        def do_POST(self):
            if self.path != "/api/predict":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_IMAGE_BYTES * 2:
                    raise ValueError("request body is empty or exceeds the size limit")
                payload = json.loads(self.rfile.read(length))
                encoded = payload.get("image_data_url") if isinstance(payload, dict) else None
                if not isinstance(encoded, str):
                    raise ValueError("expected an image data URL")
                prefix, separator, data = encoded.partition(",")
                if not separator or not prefix.startswith("data:image/"):
                    raise ValueError("expected an image data URL")
                image_bytes = base64.b64decode(data, validate=True)
                self._json(200, predict_image_bytes(model, metadata, image_bytes))
            except (ValueError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, format, *args):
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path,
                        default=Path("federated/results/repeated-seed/centralized-baseline/farm-app-package"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--allow-network", action="store_true",
                        help="explicitly allow binding beyond loopback for a controlled LAN demo")
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.allow_network:
        parser.error("bind to loopback; pass --allow-network only for an intentional LAN demo")
    package_dir = args.package_dir if args.package_dir.is_absolute() else PROJECT_ROOT / args.package_dir
    model, metadata = load_package(package_dir)
    server = FarmAppServer((args.host, args.port), make_handler(model, metadata))
    print(f"Research-only local leaf demo: http://{args.host}:{args.port}", flush=True)
    print(f"Model: {metadata.get('model_version')} · {len(metadata['class_names'])} classes; images are not persisted.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping local inference demo.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
