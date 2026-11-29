"""Compare the longer LeafCNN fits and paired encoder studies on their fixed holdouts."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

import torch

from federated.analysis.audit_transfer_study import require, score_logits, sha256, tensor_file
from federated.experiments.run_leafcnn_extension import load_images
from federated.learning.model import build_model
from federated.learning.transfer import read_json, write_json


RESULTS = Path("federated/results")
MOBILE = RESULTS / "transfer-study-20261129"
DINO = RESULTS / "dinov2-study-20261129"


@torch.inference_mode()
def leafcnn_comparison() -> dict:
    source = MOBILE / "reproduction-audit/replay-leafcnn"
    extension = MOBILE / "leafcnn-extension"
    baseline = read_json(source / "experiment_results.json")
    expected = baseline["config"]
    labels = read_json(source / "data/summary.json")["classes"]
    partition = source / "data/partition-dirichlet_alpha_0.5.json"
    datasets = {name: source / "data" / f"{name}.json" for name in ("train", "validation", "test")}
    digests = {name: sha256(path) for name, path in {**datasets, "partition": partition}.items()}
    torch.set_num_threads(4)
    inputs, targets = load_images(Path(expected["dataset"]), datasets["test"], expected["image_size"])
    model = build_model("leaf_cnn", len(labels)).to(memory_format=torch.channels_last).eval()
    comparison = {}
    for method, old_key in (("pooled", "centralized"), ("fedavg", "fedavg"), ("fedprox", "fedprox_mu_0.01")):
        folder = extension / method
        run = read_json(folder / "result.json")
        best = tensor_file(folder / "best.pt")
        settings = run["settings"]
        require(settings["manifests_sha256"] == digests, f"{method}: changed data or farm assignment")
        require(settings["seed"] == expected["seed"] and settings["image_size"] == expected["image_size"],
                f"{method}: changed seed or image size")
        require(settings == best["settings"], f"{method}: checkpoint derived from another run")
        history = run["history"]
        selected = max(history, key=lambda row: (row["macro_f1"], -row["loss"]))
        require(best["best"] == run["best_validation"] == selected, f"{method}: checkpoint selection")
        model.load_state_dict(best["state"])
        logits = torch.cat([model(batch) for batch in inputs.split(256)])
        reproduced = score_logits(logits, targets, len(labels))
        require(reproduced["confusion_matrix"] == run["test"]["confusion_matrix"], f"{method}: held-out predictions")
        old = baseline["models"][old_key]["global_test"]
        require(old["per_class_support"] == reproduced["per_class_support"], f"{method}: test class support")
        comparison[method] = {
            "reference": {k: old[k] for k in ("accuracy", "macro_f1")},
            "extended": {k: reproduced[k] for k in ("accuracy", "macro_f1")},
            "reference_zero_recall_classes": sum(value == 0.0 for value in old["per_class_recall"]),
            "extended_zero_recall_classes": sum(value == 0.0 for value in reproduced["per_class_recall"]),
            "selected_step": selected["step"], "completed_steps": run["steps"], "stop": run["stop"],
            "validation_history": history, "seconds": run["seconds"],
        }
    return {"seed": expected["seed"], "training_samples": len(read_json(datasets["train"])),
            "test_samples": len(targets), "digests": digests, "methods": comparison}


def encoder_comparison() -> dict:
    before = read_json(MOBILE / "summary.json")
    after = read_json(DINO / "summary.json")
    mobile_plan, dino_plan = [read_json(root / "plan.json") for root in (MOBILE, DINO)]
    for split in ("train", "validation", "test", *(f"partition-{p}" for p in dino_plan["config"]["partitions"])):
        path = Path("data") / f"{split}.json"
        require(sha256(MOBILE / path) == sha256(DINO / path), f"Different {split} manifest")
    require(before["classes"] == after["classes"], "Different class label orders")
    for name in ("train", "validation", "test", "plantdoc"):
        older = tensor_file(MOBILE / "features" / f"{name}.pt")
        newer = tensor_file(DINO / "features" / f"{name}.pt")
        require(older["image_sha256"] == newer["image_sha256"]
                and torch.equal(older["labels"], newer["labels"]), f"Different {name} images or labels")
    seeds = dino_plan["config"]["seeds"]
    require(seeds == mobile_plan["config"]["seeds"], "Different training seeds")
    groups = {}
    for group_key, newer in after["groups"].items():
        older = before["groups"][group_key]
        require(len(newer["runs"]) == len(older["runs"]) == len(seeds), f"Incomplete method {group_key}")
        pair = [sorted((read_json(root / "runs" / key / "results.json") for key in row["runs"]),
                       key=lambda item: item["settings"]["seed"])
                for root, row in ((MOBILE, older), (DINO, newer))]
        require(all([run["settings"]["seed"] for run in series] == seeds for series in pair),
                f"Different replication seeds in {group_key}")
        groups[group_key] = {
            "mobilenetv3": {k: older[k] for k in ("test", "external")},
            "dinov2": {k: newer[k] for k in ("test", "external", "steps_executed", "best_steps", "stops")},
            "external_accuracy_gain_by_seed": [
                new["external"]["accuracy"] - old["external"]["accuracy"] for old, new in zip(*pair)
            ],
            "dinov2_external_in_scope_prediction_fraction": mean(
                run["external"]["mapped_prediction_coverage"] for run in pair[1]
            ),
        }
    return {"external_images": after["external_samples"], "seed_count": len(seeds),
            "fit_count": sum(len(row["runs"]) for row in after["groups"].values()),
            "encoding_seconds": {name: row["encoder_seconds"] for name, row in after["dataset"].items()},
            "matching_selected_hyperparameters": all(
                before["selection"][key] == after["selection"][key] for key in ("selected_head", "selected_mu")
            ),
            "seeds": seeds, "dino_selected": after["selection"], "groups": groups}


def main():
    output = RESULTS / "learning-improvements-20261129.json"
    report = {"leafcnn": leafcnn_comparison(), "encoders": encoder_comparison()}
    write_json(output, report)
    print(f"Verified matched data and checkpoint metrics: {output}")


if __name__ == "__main__":
    main()
