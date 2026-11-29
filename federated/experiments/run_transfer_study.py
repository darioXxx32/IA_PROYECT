"""Tune on validation, then compare pooled, FedAvg, and FedProx on a frozen CNN."""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torchvision import __version__ as torchvision_version

from federated.analysis.summarize_replicates import partition_diagnostics
from federated.data_prep.prepare_data import load_partition
from federated.external_validation.evaluate_plantdoc import CLASS_MAP, expected_calibration_error
from federated.learning.aggregation import equal_state_average, weighted_state_average
from federated.learning.metrics import classification_metrics
from federated.learning.transfer import build_head, encode, read_json, save_tensors, write_json


HEAD_GRID = (
    {"hidden": 0, "dropout": 0.0, "lr": 0.003, "decay": 0.0001},
    {"hidden": 0, "dropout": 0.0, "lr": 0.001, "decay": 0.001},
    {"hidden": 192, "dropout": 0.15, "lr": 0.001, "decay": 0.0001},
    {"hidden": 192, "dropout": 0.25, "lr": 0.003, "decay": 0.001},
)
MU_GRID = (0.001, 0.01, 0.05, 0.1)
SKEW = "dirichlet_alpha_0.5"
CORE = "shared_core_dirichlet_alpha_0.5"


def split(data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return data["feature_vectors"], data["labels"]


def snapshot(model: nn.Module) -> dict:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def measure(model: nn.Module, data: tuple[torch.Tensor, torch.Tensor], classes: int, *, external=False) -> dict:
    model.eval()
    features, labels = data
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in features.split(1024)])
        probabilities = logits.softmax(dim=1)
        confidences, predicted = probabilities.max(dim=1)
        result = classification_metrics(labels.tolist(), predicted.tolist(), classes)
        result.update(samples=labels.numel(), loss=float(nn.functional.cross_entropy(logits, labels)))
        if external:
            result["ece"] = expected_calibration_error(confidences.tolist(), predicted.eq(labels).tolist())
            result["mapped_prediction_coverage"] = float(torch.isin(predicted, labels.unique()).float().mean())
    return result


def train_steps(model, optimizer, data, *, epochs, batch_size, seed, reference=(), mu=0.0):
    model.train()
    torch.manual_seed(seed)
    features, labels = data
    for _ in range(epochs):
        indices = torch.randperm(labels.numel())
        for batch in indices.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(features[batch]), labels[batch])
            if mu:
                loss = loss + (mu / 2) * sum(
                    (parameter - anchor).square().sum()
                    for parameter, anchor in zip(model.parameters(), reference)
                )
            loss.backward()
            optimizer.step()


def fit(folder: Path, settings: dict, train, validation, groups: list, classes: int) -> dict:
    """Resume a candidate from its last complete round or epoch."""
    folder.mkdir(parents=True, exist_ok=True)
    result_path, best_path, resume_path = (folder / leaf for leaf in ("validation.json", "best.pt", "resume.pt"))
    conf = settings["head"]
    if result_path.is_file():
        result = read_json(result_path)
        if result["settings"] != settings or not best_path.is_file():
            raise ValueError(f"Saved results at {folder} differ from the requested configuration")
        return result

    torch.manual_seed(settings["seed"])
    model = build_head(train[0].shape[1], classes, conf["hidden"], conf["dropout"])
    use_pooled = settings["method"] == "pooled"
    local = None if use_pooled else build_head(train[0].shape[1], classes, conf["hidden"], conf["dropout"])
    opt_params = {"lr": conf["lr"], "weight_decay": conf["decay"]}
    pooled_optimizer = torch.optim.AdamW(model.parameters(), **opt_params) if use_pooled else None
    history, best, best_state = [], None, None
    reference_score, stale, elapsed = -1.0, 0, 0.0
    if resume_path.is_file():
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume["settings"] != settings:
            raise ValueError(f"Resume settings differ for {folder}")
        model.load_state_dict(resume["state"])
        if pooled_optimizer is not None:
            pooled_optimizer.load_state_dict(resume["optimizer"])
        history, best, best_state = resume["history"], resume["best"], resume["best_state"]
        reference_score, stale, elapsed = resume["reference_score"], resume["stale"], resume["elapsed"]

    max_steps = settings["max_steps"]
    start = perf_counter()
    while len(history) < max_steps and stale < settings["patience"]:
        step = len(history) + 1
        step_seed = settings["seed"] + 10 * step
        if use_pooled:
            train_steps(model, pooled_optimizer, train, epochs=1,
                        batch_size=settings["batch_size"], seed=step_seed)
        else:
            global_state = snapshot(model)
            reference = tuple(parameter.detach() for parameter in model.parameters())
            updates = []
            for farm, data in enumerate(groups):
                local.load_state_dict(global_state)
                optimizer = torch.optim.AdamW(local.parameters(), **opt_params)
                train_steps(local, optimizer, data, epochs=settings["local_epochs"],
                            batch_size=settings["batch_size"], seed=step_seed + farm,
                            reference=reference, mu=settings["mu"])
                updates.append(snapshot(local))
            state = (equal_state_average(updates) if settings["weighting"] == "equal"
                     else weighted_state_average(updates, [y.numel() for _, y in groups]))
            model.load_state_dict(state)
        metrics = measure(model, validation, classes)
        record = {"step": step, **{key: metrics[key] for key in ("accuracy", "macro_f1", "loss")}}
        history.append(record)
        score = record["macro_f1"]
        if best is None or (score, -record["loss"]) > (best["macro_f1"], -best["loss"]):
            best, best_state = record, snapshot(model)
        if score > reference_score + settings["min_delta"]:
            reference_score, stale = score, 0
        else:
            stale += 1
        save_tensors(resume_path, {
            "settings": settings, "state": snapshot(model), "history": history,
            "optimizer": pooled_optimizer.state_dict() if pooled_optimizer else None,
            "best": best, "best_state": best_state, "reference_score": reference_score,
            "stale": stale, "elapsed": elapsed + perf_counter() - start,
        })
        if step == 1 or step % 10 == 0 or stale == settings["patience"]:
            print(f"{folder.name}: {step}/{max_steps}, validation macro-F1={score:.4f}", flush=True)
    save_tensors(best_path, {"state": best_state, "settings": settings, "best": best})
    result = {
        "settings": settings, "best_validation": best, "history": history, "steps": len(history),
        "stop": "patience" if stale >= settings["patience"] else "budget",
        "training_seconds": elapsed + perf_counter() - start,
    }
    write_json(result_path, result)
    resume_path.unlink(missing_ok=True)
    return result


def run_settings(config, method, head, seed, steps, partition, mu=0.0, weighting="sample"):
    return {
        "method": method, "head": head, "seed": seed, "max_steps": steps,
        "partition": partition, "mu": mu, "weighting": weighting,
        **{key: config[key] for key in ("local_epochs", "patience", "min_delta", "batch_size")},
    }


def select_head(folder, config, train, validation, groups_by_partition, classes):
    """Pick one common head and LR using pooled and skewed validation scores."""
    candidates = []
    for index, head in enumerate(HEAD_GRID):
        row = {"head": head}
        for method in ("pooled", "fedavg"):
            pooled = method == "pooled"
            partition = "all" if pooled else SKEW
            budget = config["tune_rounds"] * (config["local_epochs"] if pooled else 1)
            run = fit(folder / f"head-{index + 1}-{method}",
                      run_settings(config, method, head, config["tune_seed"], budget, partition),
                      train, validation, groups_by_partition.get(partition, []), classes)
            row[method] = run["best_validation"]
        row["score"] = (row["pooled"]["macro_f1"] + row["fedavg"]["macro_f1"]) / 2
        candidates.append(row)
    head = max(candidates, key=lambda row: row["score"])["head"]
    mu_candidates = []
    for value in MU_GRID:
        run = fit(folder / f"mu-{value:g}", run_settings(
            config, "fedprox", head, config["tune_seed"], config["tune_rounds"], SKEW, mu=value),
            train, validation, groups_by_partition[SKEW], classes)
        mu_candidates.append({"mu": value, "best_validation": run["best_validation"]})
    mu = max(mu_candidates, key=lambda row: (row["best_validation"]["macro_f1"],
                                            -row["best_validation"]["loss"]))["mu"]
    result = {"selected_head": head, "selected_mu": mu, "head_trials": candidates, "mu_trials": mu_candidates}
    write_json(folder / "selection.json", result)
    return result


def external_features(root: Path, output: Path, class_names: list[str], config: dict) -> dict:
    manifest = read_json(root / "manifest.json")
    rows = [{"path": row["local_path"], "label": class_names.index(CLASS_MAP[row["category"]])}
            for row in manifest["records"]]
    for row in manifest["records"]:
        actual = hashlib.sha256((root / row["local_path"]).read_bytes()).hexdigest()
        if actual != row["sha256"]:
            raise ValueError(f"External image fails checksum: {row['local_path']}")
    return encode(root, rows, output, config["image_size"], config["encoding_batch_size"],
                  config.get("encoder", "mobilenetv3"))


def final_scores(folder, result, internal, external, classes):
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    head = state["settings"]["head"]
    model = build_head(internal[0].shape[1], classes, head["hidden"], head["dropout"])
    model.load_state_dict(state["state"])
    return {**{key: result[key] for key in ("settings", "steps", "stop", "training_seconds", "best_validation")},
            "test": measure(model, internal, classes),
            "external": measure(model, external, classes, external=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config-transfer-study.json"))
    parser.add_argument("--prepare-only", action="store_true", help="encode training and validation and exit")
    args = parser.parse_args()
    config = read_json(args.config)
    torch.set_num_threads(config["threads"])
    output = Path(config["output_dir"])
    dataset = Path(config["dataset"])
    data_dir = output / "data"
    features_dir = output / "features"
    plan_path = output / "plan.json"
    if plan_path.is_file() and not all((features_dir / f"{name}.pt").is_file()
                                      for name in ("train", "validation")):
        raise ValueError("The saved study is missing training or validation features. Use a fresh output directory.")
    saved = {}
    for subset in ("train", "validation"):
        saved[subset] = encode(dataset, read_json(data_dir / f"{subset}.json"),
                               features_dir / f"{subset}.pt", config["image_size"], config["encoding_batch_size"],
                               config.get("encoder", "mobilenetv3"))
    if args.prepare_only:
        return
    classes = read_json(data_dir / "summary.json")["classes"]
    train, validation = split(saved["train"]), split(saved["validation"])
    groups_by_partition, diagnostics = {}, {}
    for name in config["partitions"]:
        partition = load_partition(data_dir, name)
        clients = [row["train_indices"] for row in partition["clients"]]
        if sorted(index for client in clients for index in client) != list(range(train[1].numel())):
            raise ValueError(f"{name} does not allocate every training image exactly once")
        groups_by_partition[name] = [(train[0][indices], train[1][indices]) for indices in clients]
        diagnostics[name] = partition_diagnostics(data_dir / f"partition-{name}.json", classes)
        diagnostics[name]["classes_present"] = [len(row["class_counts"]) for row in partition["clients"]]

    if set(saved["train"]["image_sha256"]) & set(saved["validation"]["image_sha256"]):
        raise ValueError("Training and validation share an exact image")
    plan = {
        "config": config, "head_grid": list(HEAD_GRID), "mu_grid": list(MU_GRID),
        "training_manifests": {name: saved[name]["key"]["rows_sha256"] for name in saved},
        "partition_manifests": {
            name: hashlib.sha256((data_dir / f"partition-{name}.json").read_bytes()).hexdigest()
            for name in config["partitions"]
        },
        "weights_sha256": saved["train"]["weights_sha256"],
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "torchvision": torchvision_version},
    }
    if plan_path.is_file() and read_json(plan_path) != plan:
        raise ValueError(f"Study plan differs from {plan_path}. Use another output directory.")
    write_json(plan_path, plan)
    write_json(output / "partition-diagnostics.json", diagnostics)
    selection = select_head(output / "tuning", config, train, validation, groups_by_partition, len(classes))
    frozen = []
    for seed in config["seeds"]:
        runs = [("all", "pooled", "sample")]
        runs.extend((p, method, "sample") for p in config["partitions"] for method in ("fedavg", "fedprox"))
        runs.append((SKEW, "fedavg", "equal"))
        for partition, method, weighting in runs:
            key = f"{method}-{partition}-{weighting}-seed-{seed}"
            folder = output / "runs" / key
            max_steps = config["pooled_epochs"] if method == "pooled" else config["rounds"]
            settings = run_settings(config, method, selection["selected_head"], seed, max_steps,
                                    partition, selection["selected_mu"] if method == "fedprox" else 0.0, weighting)
            result = fit(folder, settings, train, validation, groups_by_partition.get(partition, []), len(classes))
            frozen.append((key, folder, result))
            write_json(output / "progress.json", {"selected": len(frozen), "planned": len(runs) * len(config["seeds"]),
                                                  "latest": key})
    # Test data is first read after all candidates have been selected on validation.
    saved["test"] = encode(dataset, read_json(data_dir / "test.json"), features_dir / "test.pt",
                           config["image_size"], config["encoding_batch_size"], config.get("encoder", "mobilenetv3"))
    external = external_features(Path(config["external_root"]), features_dir / "plantdoc.pt", classes, config)
    digests = {name: set(info["image_sha256"]) for name, info in saved.items()}
    split_names = list(digests)
    for index, a in enumerate(split_names):
        for b in split_names[:index]:
            if digests[a] & digests[b]:
                raise ValueError(f"{a} and {b} share exact images")
    if set(external["image_sha256"]) & set.union(*digests.values()):
        raise ValueError("External benchmark shares exact images with an internal split")
    summary = {}
    for key, folder, result in frozen:
        scores = final_scores(folder, result, split(saved["test"]), split(external), len(classes))
        write_json(folder / "results.json", scores)
        settings = scores["settings"]
        group = "/".join(settings[k] for k in ("method", "partition", "weighting"))
        summary.setdefault(group, []).append(dict(key=key, **scores))
    write_json(output / "summary.json", {
        "selection": selection, "partitions": diagnostics, "classes": classes,
        "dataset": {name: {"rows": len(info["labels"]), "unique_hashes": len(digests[name]),
                           "encoder_seconds": info["encoder_seconds"]} for name, info in saved.items()},
        "external_samples": len(external["labels"]), "groups": {
            name: {"runs": [score["key"] for score in scores],
                   **{subset: {metric: {"mean": statistics.mean(values), "sd": statistics.pstdev(values)}
                               for metric in ("accuracy", "macro_f1")
                               for values in [[score[subset][metric] for score in scores]]}
                      for subset in ("test", "external")},
                   "best_steps": [score["best_validation"]["step"] for score in scores],
                   "steps_executed": [score["steps"] for score in scores],
                   "stops": [score["stop"] for score in scores],
                   "mean_training_seconds": statistics.mean(score["training_seconds"] for score in scores)}
            for name, scores in summary.items()
        },
    })


if __name__ == "__main__":
    main()
