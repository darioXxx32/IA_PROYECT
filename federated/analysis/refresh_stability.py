"""Recompute S_delta-accuracy for saved result JSONs using the declared metric."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from federated.learning.metrics import round_stability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("federated/results"))
    args = parser.parse_args()
    files = list(args.root.rglob("experiment_results.json"))
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        result["stability_s_delta_accuracy"] = {
            name: round_stability([row["validation"]["accuracy"] for row in model["rounds"]])
            for name, model in result["models"].items() if "rounds" in model
        }
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Refreshed the declared population stability metric in {len(files)} result files.")


if __name__ == "__main__":
    main()
