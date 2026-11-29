"""Train the full LeafCNN longer on the original common-holdout manifests."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from federated.data_prep.data import LeafImageDataset
from federated.learning.aggregation import weighted_state_average
from federated.learning.metrics import classification_metrics
from federated.learning.model import build_model
from federated.learning.transfer import read_json, save_tensors, write_json


STUDY = Path("federated/results/transfer-study-20261129")
PARTITION = "dirichlet_alpha_0.5"


def load_images(root: Path, manifest: Path, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    source = LeafImageDataset(root, manifest, size)
    loader = torch.utils.data.DataLoader(source, batch_size=256, shuffle=False)
    batches = [(images.mul_(2).sub_(1), labels) for images, labels in loader]
    return torch.cat([images for images, _ in batches]).contiguous(memory_format=torch.channels_last), torch.cat(
        [labels for _, labels in batches]
    )


def update(model, optimizer, data, indices, batch_size, seed, reference, mu):
    model.train()
    images, labels = data
    rng = torch.Generator().manual_seed(seed)
    order = indices[torch.randperm(len(indices), generator=rng)]
    for batch in order.split(batch_size):
        x = images[batch].contiguous(memory_format=torch.channels_last)
        flips = torch.rand(len(batch), 1, 1, 1, generator=rng) < 0.5
        gain = 0.8 + 0.4 * torch.rand(len(batch), 1, 1, 1, generator=rng)
        bias = 0.12 * (2 * torch.rand(len(batch), 1, 1, 1, generator=rng) - 1)
        x = (torch.where(flips, x.flip(-1), x) * gain + bias).clamp_(-1, 1)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), labels[batch])
        if mu:
            penalty = sum((p - reference[name]).square().sum() for name, p in model.named_parameters())
            loss = loss + mu / 2 * penalty
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, data, classes):
    model.eval()
    images, labels = data
    logits = torch.cat([model(images[i:i + 256]) for i in range(0, len(images), 256)])
    scores = classification_metrics(labels.tolist(), logits.argmax(1).tolist(), classes)
    return {**scores, "samples": len(labels), "loss": float(F.cross_entropy(logits, labels))}


def checkpoint(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fit(folder, settings, data, validation, clients, classes):
    folder.mkdir(parents=True, exist_ok=True)
    final, best_path, resume = (folder / name for name in ("validation.json", "best.pt", "resume.pt"))
    if final.exists():
        result = read_json(final)
        if result["settings"] != settings or not best_path.is_file():
            raise ValueError(f"Different study settings at {folder}")
        return result
    torch.manual_seed(settings["seed"])
    global_model = build_model("leaf_cnn", classes).to(memory_format=torch.channels_last)
    participant = build_model("leaf_cnn", classes).to(memory_format=torch.channels_last)
    optimizers = [torch.optim.Adam(participant.parameters(), lr=settings["learning_rate"]) for _ in clients]
    history, completed, significant, stale, elapsed = [], 0, -1.0, 0, 0.0
    best, best_state = None, None
    if resume.is_file():
        saved = torch.load(resume, weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"Different resume settings at {folder}")
        global_model.load_state_dict(saved["state"])
        for opt, state in zip(optimizers, saved["optimizers"]):
            opt.load_state_dict(state)
        history, completed, significant, stale, elapsed = (
            saved[k] for k in ("history", "completed", "significant", "stale", "elapsed")
        )
        best, best_state = saved["best"], saved["best_state"]

    start = perf_counter()
    max_steps = settings["max_steps"]
    while completed < max_steps and stale < settings["patience"]:
        step = completed + 1
        rate = settings["learning_rate"] * (0.1 + 0.9 * (1 + math.cos(math.pi * completed / max_steps)) / 2)
        reference = checkpoint(global_model)
        updates, counts = [], []
        for farm, (ids, opt) in enumerate(zip(clients, optimizers)):
            participant.load_state_dict(reference)
            opt.param_groups[0]["lr"] = rate
            update(participant, opt, data, ids, settings["batch_size"],
                   settings["seed"] + 10 * step + farm, reference, settings["mu"])
            updates.append(checkpoint(participant))
            counts.append(len(ids))
        global_model.load_state_dict(weighted_state_average(updates, counts))
        completed = step
        if step == 1 or step % settings["validate_every"] == 0 or step == max_steps:
            scores = evaluate(global_model, validation, classes)
            record = {"step": step, "learning_rate": rate, **{
                key: scores[key] for key in ("accuracy", "macro_f1", "loss")
            }}
            history.append(record)
            if best is None or (record["macro_f1"], -record["loss"]) > (best["macro_f1"], -best["loss"]):
                best, best_state = record, checkpoint(global_model)
            if record["macro_f1"] > significant + settings["min_delta"]:
                stale, significant = 0, record["macro_f1"]
            else:
                stale += 1
            print(f"{folder.name} {step}/{max_steps}: val accuracy {record['accuracy']:.2%}, macro-F1 {record['macro_f1']:.4f}", flush=True)
        save_tensors(resume, {"settings": settings, "state": checkpoint(global_model),
                              "optimizers": [opt.state_dict() for opt in optimizers], "history": history,
                              "completed": completed, "significant": significant, "stale": stale,
                              "best": best, "best_state": best_state, "elapsed": elapsed + perf_counter() - start})
    save_tensors(best_path, {"settings": settings, "state": best_state, "best": best})
    result = {"settings": settings, "steps": completed, "history": history, "best_validation": best,
              "stop": "patience" if stale >= settings["patience"] else "budget",
              "seconds": elapsed + perf_counter() - start}
    write_json(final, result)
    resume.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY / "reproduction-audit" / "replay-leafcnn")
    parser.add_argument("--output", type=Path, default=STUDY / "leafcnn-extension")
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--method", choices=("pooled", "fedavg", "fedprox"), required=True)
    args = parser.parse_args()
    if args.rounds < 4 or args.learning_rate <= 0 or args.threads < 1:
        parser.error("rounds must be at least 4 and threads and learning rate must be positive")
    torch.set_num_threads(args.threads)
    config = read_json(args.source / "experiment_results.json")["config"]
    files = args.source / "data"
    names = read_json(files / "summary.json")["classes"]
    paths = {k: files / f"{k}.json" for k in ("train", "validation", "test")}
    partition = files / f"partition-{PARTITION}.json"
    settings = {"max_steps": args.rounds, "learning_rate": args.learning_rate, "batch_size": config["batch_size"],
                "seed": config["seed"], "method": args.method, "validate_every": 4, "min_delta": 0.0005,
                "patience": 6, "mu": config["fedprox_mu"] if args.method == "fedprox" else 0.0,
                "threads": args.threads, "image_size": config["image_size"], "software": str(torch.__version__),
                "manifests_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for k, p in {**paths, "partition": partition}.items()}}
    root = Path(config["dataset"])
    train = load_images(root, paths["train"], settings["image_size"])
    validation = load_images(root, paths["validation"], settings["image_size"])
    ids = [row["train_indices"] for row in read_json(partition)["clients"]]
    if sorted(i for group in ids for i in group) != list(range(len(train[1]))):
        raise ValueError("Farm manifests must partition training rows exactly once")
    clients = [torch.arange(len(train[1]))] if args.method == "pooled" else [torch.tensor(rows) for rows in ids]
    folder = args.output / args.method
    result = fit(folder, settings, train, validation, clients, len(names))
    best = torch.load(folder / "best.pt", weights_only=True)
    model = build_model("leaf_cnn", len(names)).to(memory_format=torch.channels_last)
    model.load_state_dict(best["state"])
    result["test"] = evaluate(model, load_images(root, paths["test"], settings["image_size"]), len(names))
    write_json(folder / "result.json", result)
    print(args.method, "selected", best["best"]["step"], "test accuracy", result["test"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
