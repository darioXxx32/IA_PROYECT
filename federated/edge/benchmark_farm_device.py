"""Measure the packaged LeafLab inference path on the current device."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

from federated.edge.farm_app import load_package, predict_image_bytes

if sys.platform.startswith("linux"):
    import resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=Path(
        "federated/results/repeated-seed/centralized-baseline/farm-app-package"))
    parser.add_argument("--manifest", type=Path, default=Path("servidor/operacion/results/rabbitmq/data/test.json"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    paths = {}
    for row in json.loads(args.manifest.read_bytes()):
        paths.setdefault(row["label"], row["path"])
    if not paths:
        raise ValueError("the manifest has no sample images")
    inputs = [(path, (args.dataset / path).read_bytes()) for _, path in sorted(paths.items())]
    torch.set_num_threads(2)
    started = time.perf_counter()
    model, metadata = load_package(args.package_dir)
    load_ms = (time.perf_counter() - started) * 1000
    for _, image in inputs[:10]:
        predict_image_bytes(model, metadata, image)
    records = []
    for iteration in range(100):
        path, image = inputs[iteration % len(inputs)]
        started = time.perf_counter()
        prediction = predict_image_bytes(model, metadata, image)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if len(prediction["top_predictions"]) != 3:
            raise RuntimeError(f"unexpected prediction shape for {path}")
        records.append({"image": path, "ms": elapsed_ms})
    durations = sorted(r["ms"] for r in records)
    board_file = Path("/proc/device-tree/model")
    board = board_file.read_bytes().rstrip(b"\0").decode() if board_file.exists() else platform.machine()
    result = {
        "device": board, "system": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "model_version": metadata["model_version"], "model_sha256": metadata["model_sha256"],
        "manifest": str(args.manifest), "distinct_images": len(inputs), "warm_up": min(10, len(inputs)),
        "measurement": "in-memory JPEG bytes through decode, resize, CNN and calibrated top three",
        "package_load_ms": load_ms, "median_ms": statistics.median(durations),
        "p95_ms": durations[math.ceil(0.95 * len(durations)) - 1],
        "peak_rss_mib": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                         if sys.platform.startswith("linux") else None),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{board}: {len(records)} predictions, median {result['median_ms']:.2f} ms, "
          f"p95 {result['p95_ms']:.2f} ms")


if __name__ == "__main__":
    main()
