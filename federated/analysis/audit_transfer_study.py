"""Rescore transfer checkpoints independently and compare a fresh replay."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
from torch.nn import functional as F

from federated.external_validation.evaluate_plantdoc import CLASS_MAP


STUDY = Path("federated/results/transfer-study-20261129")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_file(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def inputs(study: Path, plan: dict, classes: list[str]) -> tuple[dict, dict]:
    config = plan["config"]
    external = Path(config["external_root"])
    external_rows = read(external / "manifest.json")["records"]
    rows_by_split = {
        name: read(study / "data" / f"{name}.json")
        for name in ("train", "validation", "test")
    }
    rows_by_split["plantdoc"] = [
        {"path": row["local_path"], "label": classes.index(CLASS_MAP[row["category"]])}
        for row in external_rows
    ]
    caches, digests = {}, {}
    for name, rows in rows_by_split.items():
        root = external if name == "plantdoc" else Path(config["dataset"])
        saved = tensor_file(study / "features" / f"{name}.pt")
        hashes = [sha256(root / row["path"]) for row in rows]
        labels = [row["label"] for row in rows]
        require(saved["image_sha256"] == hashes, f"{name} image bytes differ from the feature cache")
        require(saved["labels"].tolist() == labels, f"{name} labels differ from manifest")
        width = 768 if config.get("encoder") == "dinov2" else 576
        require(tuple(saved["feature_vectors"].shape) == (len(rows), width), f"{name} feature shape")
        require(saved["weights_sha256"] == plan["weights_sha256"], f"{name} encoder hash")
        require(len(set(hashes)) == len(rows), f"{name} contains exact duplicate rows")
        if name == "plantdoc":
            require(hashes == [row["sha256"] for row in external_rows], "PlantDoc source checksum")
        else:
            cap = config[f"max_{name}_per_class"]
            require(set(np.bincount(labels, minlength=len(classes))) == {cap}, f"{name} class counts")
            require(all(classes[row["label"]] == row["class_name"] for row in rows), f"{name} label order")
        caches[name], digests[name] = saved, set(hashes)
    overlap = {f"{left}/{right}": len(digests[left] & digests[right])
               for left, right in itertools.combinations(digests, 2)}
    require(not any(overlap.values()), f"Exact duplicates cross splits: {overlap}")
    training = rows_by_split["train"]
    counts = {}
    for name in config["partitions"]:
        manifest = study / "data" / f"partition-{name}.json"
        require(sha256(manifest) == plan["partition_manifests"][name], f"{name} manifest checksum")
        farms = read(manifest)["clients"]
        require(len(farms) == config["num_clients"], f"{name} farm count")
        groups = [farm["train_indices"] for farm in farms]
        require(sorted(itertools.chain.from_iterable(groups)) == list(range(len(training))),
                f"{name} assigns an example more than once or omits it")
        for farm, group in zip(farms, groups):
            observed = {}
            for index in group:
                label = training[index]["class_name"]
                observed[label] = observed.get(label, 0) + 1
            require(farm["sample_count"] == len(group) and farm["class_counts"] == observed,
                    f"{name} {farm['client_id']} data counts")
        counts[name] = [len(group) for group in groups]
    return caches, {"counts": {k: len(v) for k, v in digests.items()},
                    "exact_overlap": overlap, "farm_sample_counts": counts}


@torch.inference_mode()
def score_head(state: dict, data: dict, classes: int) -> dict:
    features, labels = data["feature_vectors"], data["labels"]
    hidden = F.linear(F.layer_norm(features, (features.shape[1],)), state["1.weight"], state["1.bias"])
    logits = F.linear(F.gelu(hidden), state["4.weight"], state["4.bias"]) if "4.weight" in state else hidden
    return score_logits(logits, labels, classes)


def score_logits(logits: torch.Tensor, labels: torch.Tensor, classes: int) -> dict:
    require(torch.isfinite(logits).all().item(), "Non-finite scores")
    pred = logits.argmax(1).numpy()
    label = labels.numpy()
    confusion = np.bincount(label * classes + pred, minlength=classes * classes).reshape(classes, classes)
    support = confusion.sum(axis=1)
    diagonal = confusion.diagonal()
    present = support > 0
    f1 = 2 * diagonal[present] / (support[present] + confusion.sum(axis=0)[present])
    recall = np.divide(diagonal, support, out=np.zeros(classes, dtype=float), where=present)
    return {"accuracy": float(diagonal.sum() / len(label)), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion.tolist(), "per_class_recall": recall.tolist(),
            "per_class_support": support.tolist(), "loss": float(F.cross_entropy(logits, labels))}


def verify_validation(log: dict) -> None:
    history, config = log["history"], log["settings"]
    require([row["step"] for row in history] == list(range(1, log["steps"] + 1)), "Incomplete epoch or round log")
    require(log["best_validation"] == max(history, key=lambda row: (row["macro_f1"], -row["loss"])),
            "Best checkpoint disagrees with validation ledger")
    reference, stale = -1.0, 0
    for row in history:
        require(stale < config["patience"], "Training continued after exhausting patience")
        if row["macro_f1"] > reference + config["min_delta"]:
            reference, stale = row["macro_f1"], 0
        else:
            stale += 1
    expected = "patience" if stale == config["patience"] else "budget"
    require(log["stop"] == expected and log["steps"] <= config["max_steps"], "Invalid stopping reason")
    if expected == "budget":
        require(log["steps"] == config["max_steps"], "Training stopped before cap and patience")


def audit(study: Path, replay: Path | None) -> dict:
    summary = read(study / "summary.json")
    plan = read(study / "plan.json")
    classes = summary["classes"]
    study_config = plan["config"]
    torch.set_num_threads(study_config["threads"])
    caches, audit_inputs = inputs(study, plan, classes)
    expected_groups = {"pooled/all/sample", "fedavg/dirichlet_alpha_0.5/equal"}
    expected_groups.update(f"{method}/{partition}/sample" for method in ("fedavg", "fedprox")
                           for partition in study_config["partitions"])
    require(set(summary["groups"]) == expected_groups, "Study result groups are incomplete")
    selection = summary["selection"]
    require(selection == read(study / "tuning" / "selection.json"), "Tuning selection differs from summary")
    require(all(math.isclose(row["score"], mean(row[method]["macro_f1"] for method in ("pooled", "fedavg")))
                for row in selection["head_trials"]), "Incorrect classifier ranking score")
    require(selection["selected_head"] == max(selection["head_trials"], key=lambda row: row["score"])["head"],
            "Selected classifier differs from tuning ledger")
    require(selection["selected_mu"] == max(selection["mu_trials"], key=lambda row: (
        row["best_validation"]["macro_f1"], -row["best_validation"]["loss"]))["mu"],
        "Selected proximal strength differs from tuning ledger")
    if replay:
        other = read(replay / "summary.json")
        other_plan = read(replay / "plan.json")
        for key in ("training_manifests", "partition_manifests", "weights_sha256", "software"):
            require(plan[key] == other_plan[key], f"Replay changed {key}")
        require(selection == other["selection"], "Replay selected different hyperparameters")
        require(summary["groups"].keys() == other["groups"].keys(), "Replay result groups differ")
        for name, cached in caches.items():
            fresh = tensor_file(replay / "features" / f"{name}.pt")
            require(fresh["image_sha256"] == cached["image_sha256"], f"Replay changed {name} image bytes")
            require(torch.equal(fresh["labels"], cached["labels"]), f"Replay changed {name} labels")
            require(torch.equal(fresh["feature_vectors"], cached["feature_vectors"]), f"Replay changed {name} features")

    count, stops, tensors = 0, 0, 0
    for group_key, group in summary["groups"].items():
        seed_set = set()
        recomputed = {"test": [], "external": []}
        require(len(group["runs"]) == len(study_config["seeds"]), f"{group_key} wrong run count")
        for key in group["runs"]:
            folder = study / "runs" / key
            record = read(folder / "results.json")
            log = read(folder / "validation.json")
            ckpt = tensor_file(folder / "best.pt")
            config = log["settings"]
            require("/".join(config[k] for k in ("method", "partition", "weighting")) == group_key,
                    f"{key} belongs to another result group")
            seed_set.add(config["seed"])
            verify_validation(log)
            require(config == record["settings"] == ckpt["settings"], f"{key} settings disagree")
            require(log["best_validation"] == record["best_validation"] == ckpt["best"], f"{key} checkpoint mismatch")
            require(log["stop"] == record["stop"] and log["steps"] == record["steps"], f"{key} endpoint log mismatch")
            state = ckpt["state"]
            for subset, data_name in (("validation", "validation"), ("test", "test"), ("external", "plantdoc")):
                scored = score_head(state, caches[data_name], len(classes))
                expected = log["best_validation"] if subset == "validation" else record[subset]
                for metric in ("accuracy", "macro_f1", "loss"):
                    require(math.isclose(expected[metric], scored[metric], abs_tol=1e-7, rel_tol=1e-6),
                            f"{key} {subset} {metric} mismatch")
                if subset != "validation":
                    for metric in ("confusion_matrix", "per_class_recall", "per_class_support"):
                        require(scored[metric] == expected[metric], f"{key} {subset} {metric} mismatch")
                    recomputed[subset].append(scored)
            if replay:
                other_folder = replay / "runs" / key
                fresh_log = read(other_folder / "validation.json")
                fresh_result = read(other_folder / "results.json")
                fresh_ckpt = tensor_file(other_folder / "best.pt")
                for field in ("settings", "history", "steps", "stop", "best_validation"):
                    require(log[field] == fresh_log[field], f"{key} replay validation {field}")
                for subset in ("test", "external"):
                    require(record[subset] == fresh_result[subset], f"{key} replay {subset} scores")
                require(state.keys() == fresh_ckpt["state"].keys(), f"{key} replay checkpoint shape")
                for name, values in state.items():
                    require(torch.equal(values, fresh_ckpt["state"][name]), f"{key} replay weights {name}")
                    tensors += 1
            count += 1
            stops += log["stop"] == "patience"
        require(seed_set == set(study_config["seeds"]), f"{group_key} missing model seeds")
        for subset, results in recomputed.items():
            for metric in ("accuracy", "macro_f1"):
                values = [run[metric] for run in results]
                require(math.isclose(group[subset][metric]["mean"], mean(values), abs_tol=1e-12),
                        f"{group_key} {subset} mean")
                require(math.isclose(group[subset][metric]["sd"], pstdev(values), abs_tol=1e-12),
                        f"{group_key} {subset} SD")
    return {**audit_inputs, "checkpoints_rescored": count, "early_stops_verified": stops,
            "training_replayed": replay is not None, "exact_tensor_matches": tensors,
            "head_parameter_count": sum(v.numel() for v in state.values())}


@torch.inference_mode()
def audit_leafcnn(study: Path, reference: Path) -> dict:
    from torch.utils.data import DataLoader

    from federated.data_prep.data import LeafImageDataset
    from federated.learning.model import build_model

    for name in ("validation", "test"):
        require(sha256(study / "data" / f"{name}.json") == sha256(reference / "data" / f"{name}.json"),
                f"LeafCNN {name} examples differ from the expanded comparison")
    result = read(reference / "experiment_results.json")
    config = result["config"]
    torch.set_num_threads(config["torch_threads"])
    require(result["architecture"] == "leaf_cnn", "Reference must use LeafCNN")
    expected = {"centralized", "fedavg", f"fedprox_mu_{config['fedprox_mu']:g}"}
    require(set(result["models"]) == expected, "LeafCNN comparison is missing a method")
    count = result["class_count"]
    seed = config["seed"]
    run_id = result["run_id"]
    dataset = LeafImageDataset(Path(config["dataset"]), reference / "data" / "test.json", config["image_size"])
    partition = read(reference / "data" / f"partition-{config['partition']}.json")
    farms = partition["clients"]
    total = sum(farm["sample_count"] for farm in farms)
    model = build_model(config["architecture"], count).eval()
    previous = study / "reference-leafcnn"
    stats, rounds_checked, prior_models_matched = {}, 0, 0
    for method, saved in result["models"].items():
        state = tensor_file(reference / f"{method}_model.pt")
        model.load_state_dict(state)
        batches = [(model(img), label) for img, label in DataLoader(dataset, batch_size=config["batch_size"])]
        metrics = score_logits(torch.cat([scores for scores, _ in batches]),
                               torch.cat([labels for _, labels in batches]), count)
        require(metrics["confusion_matrix"] == saved["global_test"]["confusion_matrix"],
                f"{method} LeafCNN independent test predictions differ")
        for metric in ("accuracy", "macro_f1"):
            require(math.isclose(metrics[metric], saved["global_test"][metric]), f"{method} LeafCNN test {metric}")
        stats[method] = {metric: metrics[metric] for metric in ("accuracy", "macro_f1")}
        earlier = previous / f"{method}_model.pt"
        if earlier.is_file():
            prior = tensor_file(earlier)
            require(all(torch.equal(tensor, prior[name]) for name, tensor in state.items()),
                    f"{method} LeafCNN weights differ from earlier same-holdout reference")
            prior_models_matched += 1
        if method == "centralized":
            continue
        require(len(saved["rounds"]) == config["rounds"], f"{method} missing federated rounds")
        for round_number, row in enumerate(saved["rounds"], 1):
            require(row["round"] == round_number, f"{method} round log is incomplete")
            file = f"round-{round_number:04d}.ckpt"
            clients = [
                tensor_file(reference / "checkpoints" / "farms" / farm["client_id"] / method / run_id / file)
                for farm in farms
            ]
            global_state = tensor_file(reference / "checkpoints" / "global" / method / run_id / file)["model_state"]
            for farm, client in zip(farms, clients):
                require(client["farm_id"] == farm["client_id"] and client["round"] == round_number,
                        f"{method} incorrectly linked local checkpoint")
            for key in global_state:
                average = sum(client["model_state"][key] * (farm["sample_count"] / total)
                              for client, farm in zip(clients, farms))
                require(torch.equal(average, global_state[key]), f"{method} global round {round_number} {key}")
            rounds_checked += 1
        require(all(torch.equal(tensor, global_state[name]) for name, tensor in state.items()),
                f"{method} final checkpoint differs from the last round")
    return {"seed": seed, "test_images": len(dataset), "training_images": total, "test_metrics": stats,
            "federated_averages_verified": rounds_checked, "earlier_leafcnn_models_matched": prior_models_matched}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--leafcnn", type=Path, help="Optional completed three-method LeafCNN reference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit_report = audit(args.study, args.replay)
    if args.leafcnn:
        audit_report["leafcnn_reference"] = audit_leafcnn(args.study, args.leafcnn)
    report = json.dumps(audit_report, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
