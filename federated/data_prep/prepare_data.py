"""Create reproducible stratified splits and three-farm partitions."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PARTITION_NAMES = ("iid", "dirichlet_alpha_1.0", "dirichlet_alpha_0.5", "dominant_85_7.5")


def dirichlet_alpha(value: str) -> float:
    try:
        alpha = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Dirichlet alpha must be a number") from exc
    if not math.isfinite(alpha) or alpha <= 0:
        raise argparse.ArgumentTypeError("Dirichlet alpha must be finite and positive")
    return alpha


def dirichlet_partition_name(alpha: float) -> str:
    return f"dirichlet_alpha_{alpha}"


def load_partition(data_dir: Path, name: str) -> dict:
    path = data_dir / f"partition-{name}.json"
    if not path.is_file():
        raise SystemExit(f"Partition not prepared: {path}. Run federated.data_prep.prepare_data with the same config and alpha.")
    return json.loads(path.read_text(encoding="utf-8"))


def _readable(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def _largest_remainder(total: int, proportions: np.ndarray) -> list[int]:
    raw = proportions * total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts))[: total - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def prepare(dataset_root: Path, output_dir: Path, seed: int, clients: int,
            validation_fraction: float, test_fraction: float,
            max_train_per_class: int | None = None,
            max_validation_per_class: int | None = None,
            max_test_per_class: int | None = None,
            split_seed: int | None = None,
            partition_seed: int | None = None,
            duplicate_groups: list[list[str]] | None = None,
            extra_dirichlet_alphas: tuple[float, ...] = (),
            deduplicate_exact: bool = False, shared_core_fraction: float = 0.0) -> dict:
    if clients < 2:
        raise ValueError("at least two clients are required")
    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("validation/test fractions must be positive and sum to less than one")
    if not 0 <= shared_core_fraction < 1:
        raise ValueError("shared_core_fraction must be in [0, 1)")
    excluded_paths = {path for group in duplicate_groups or [] for path in sorted(group)[1:]} if deduplicate_exact else set()
    split_seed = seed if split_seed is None else split_seed
    partition_seed = seed if partition_seed is None else partition_seed
    py_rng = random.Random(split_seed)
    np_rng = np.random.default_rng(partition_seed)
    classes = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"no class directories found in {dataset_root}")
    candidate_splits: dict[str, list[dict]] = {name: [] for name in ("train", "validation", "test")}
    for label, class_name in enumerate(classes):
        paths = [p for p in (dataset_root / class_name).iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                 and p.relative_to(dataset_root).as_posix() not in excluded_paths]
        paths.sort()
        py_rng.shuffle(paths)
        n = len(paths)
        n_test = max(1, round(n * test_fraction)) if n >= 3 else 0
        n_val = max(1, round(n * validation_fraction)) if n - n_test >= 2 else 0
        class_paths = {
            "test": paths[:n_test],
            "validation": paths[n_test:n_test + n_val],
            "train": paths[n_test + n_val:],
        }
        for split, paths_for_split in class_paths.items():
            for path in paths_for_split:
                candidate_splits[split].append({"path": path.relative_to(dataset_root).as_posix(),
                                                "label": label, "class_name": class_name})

    # Keep exact byte-identical files together so copies cannot straddle the
    # train/validation/test boundary. Caps and image-readability checks are
    # applied after this group assignment.
    path_to_split = {row["path"]: split for split, rows in candidate_splits.items() for row in rows}
    rows_by_path = {row["path"]: row for rows in candidate_splits.values() for row in rows}
    for group in duplicate_groups or []:
        present = [path for path in group if path in path_to_split]
        assigned = {path_to_split[path] for path in present}
        if len(assigned) < 2:
            continue
        anchor = group[0] if group[0] in path_to_split else present[0]
        target_split = path_to_split[anchor]
        for path in present:
            source_split = path_to_split[path]
            if source_split == target_split:
                continue
            candidate_splits[source_split].remove(rows_by_path[path])
            candidate_splits[target_split].append(rows_by_path[path])
            path_to_split[path] = target_split

    split_caps = {"train": max_train_per_class,
                  "validation": max_validation_per_class,
                  "test": max_test_per_class}
    splits: dict[str, list[dict]] = {name: [] for name in candidate_splits}
    for split, candidates in candidate_splits.items():
        for label, class_name in enumerate(classes):
            class_rows = [row for row in candidates if row["label"] == label]
            cap = split_caps[split]
            if cap is not None:
                class_rows = class_rows[:cap]
            splits[split].extend(row for row in class_rows
                                 if _readable(dataset_root / row["path"]))
    train_by_class: dict[int, list[dict]] = defaultdict(list)
    for row in splits["train"]:
        train_by_class[row["label"]].append(row)
    flat_train = splits["train"]
    class_ids_by_label = {
        label: [i for i, row in enumerate(flat_train) if row["label"] == label]
        for label in range(len(classes))
    }
    alphas = {dirichlet_partition_name(alpha): alpha for alpha in (1.0, 0.5, *extra_dirichlet_alphas)}
    core_name = "shared_core_dirichlet_alpha_0.5"
    partition_names = tuple(dict.fromkeys((*PARTITION_NAMES, *alphas)))
    partitions = {name: [[] for _ in range(clients)] for name in partition_names}
    # Preserve the established partition streams and make custom alpha results independent of CLI order.
    rngs = {name: np_rng if name in PARTITION_NAMES else np.random.default_rng(partition_seed)
            for name in partition_names}
    for label, class_ids in class_ids_by_label.items():
        for mode, groups in partitions.items():
            shuffled = class_ids.copy()
            rng = rngs[mode]
            rng.shuffle(shuffled)
            if mode == "iid":
                proportions = np.full(clients, 1.0 / clients)
            elif mode in alphas:
                proportions = rng.dirichlet(np.full(clients, alphas[mode]))
            else:
                owner = label % clients
                proportions = np.full(clients, 0.075)
                proportions[owner] = 0.85
            counts = _largest_remainder(len(shuffled), proportions)
            cursor = 0
            for client_id, count in enumerate(counts):
                groups[client_id].extend(shuffled[cursor:cursor + count])
                cursor += count
    for name, groups in partitions.items():
        for group in groups:
            rngs[name].shuffle(group)
    if shared_core_fraction:
        # Mix the realized allocation of each class with a uniform share. This
        # uses the same draws and label totals as the unmitigated reference.
        source = partitions["dirichlet_alpha_0.5"]
        alphas[core_name] = 0.5
        rngs[core_name] = np.random.default_rng(partition_seed)
        core_groups = [[] for _ in range(clients)]
        label_by_index = [row["label"] for row in flat_train]
        source_ids = [
            {label: [index for index in group if label_by_index[index] == label]
             for label in class_ids_by_label}
            for group in source
        ]
        for label, indices in class_ids_by_label.items():
            if not indices:
                continue
            label_ids = [index for client in source_ids for index in client[label]]
            rngs[core_name].shuffle(label_ids)
            raw = np.array([len(client[label]) for client in source_ids], dtype=float) / len(indices)
            counts = _largest_remainder(len(indices), (1 - shared_core_fraction) * raw + shared_core_fraction / clients)
            cursor = 0
            for group, count in zip(core_groups, counts):
                group.extend(label_ids[cursor:cursor + count])
                cursor += count
        for group in core_groups:
            rngs[core_name].shuffle(group)
        partitions[core_name] = core_groups
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (output_dir / f"{split}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    flat_test = splits["test"]
    test_by_class: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(flat_test):
        test_by_class[row["label"]].append(index)
    partition_test_indices = {name: [[] for _ in range(clients)] for name in partitions}
    for name, groups in partitions.items():
        for label in range(len(classes)):
            test_ids = test_by_class[label].copy()
            rngs[name].shuffle(test_ids)
            client_train_counts = [sum(flat_train[idx]["label"] == label for idx in group)
                                   for group in groups]
            if sum(client_train_counts) == 0:
                allocations = _largest_remainder(len(test_ids), np.full(clients, 1.0 / clients))
            else:
                proportions = np.array(client_train_counts, dtype=float) / sum(client_train_counts)
                allocations = _largest_remainder(len(test_ids), proportions)
            cursor = 0
            for client_id, count in enumerate(allocations):
                partition_test_indices[name][client_id].extend(test_ids[cursor:cursor + count])
                cursor += count
        counts = []
        for client_id, indices in enumerate(groups):
            class_counts = Counter(flat_train[index]["class_name"] for index in indices)
            counts.append({"client_id": f"farm-{client_id + 1}", "sample_count": len(indices),
                           "class_counts": dict(sorted(class_counts.items())),
                           "train_indices": indices,
                           "test_indices": partition_test_indices[name][client_id]})
        (output_dir / f"partition-{name}.json").write_text(
            json.dumps({"seed": partition_seed,
                        "split_seed": split_seed,
                        "partition_seed": partition_seed,
                        "alpha": alphas.get(name),
                        **({"shared_core_fraction": shared_core_fraction} if name == core_name else {}),
                        "design": "class-owner receives 85%; each other client receives 7.5%"
                                  if name == "dominant_85_7.5" else name,
                        "clients": counts}, indent=2), encoding="utf-8")
    split_sets = [{row["path"] for row in rows} for rows in splits.values()]
    if any(split_sets[a] & split_sets[b] for a in range(3) for b in range(a + 1, 3)):
        raise RuntimeError("data leakage detected between splits")
    return {"seed": seed, "split_seed": split_seed, "partition_seed": partition_seed,
            "classes": classes,
            "split_counts": {name: len(rows) for name, rows in splits.items()},
            "partition_counts": {name: [len(group) for group in groups]
                                 for name, groups in partitions.items()},
            "duplicate_groups_considered": len(duplicate_groups or []),
            "duplicate_split_policy": (
                "Keep the lexicographically first path from each audited exact-hash group."
                if deduplicate_exact else "Exact-hash duplicate groups remain within one split."
                if duplicate_groups else "No exact-hash duplicate manifest supplied."),
            **({"audited_duplicate_paths_excluded": len(excluded_paths)} if deduplicate_exact else {}),
            "split_manifest_directory": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("federated/configs/config.json"))
    parser.add_argument("--dirichlet-alpha", type=dirichlet_alpha, nargs="+", default=(),
                        help="also prepare each supplied Dirichlet alpha on the same image split")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    root = Path(config["dataset"])
    output = Path(config["output_dir"]) / "data"
    duplicate_groups = None
    duplicate_manifest = config.get("duplicate_groups_file")
    if duplicate_manifest:
        manifest_path = Path(duplicate_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        duplicate_groups = manifest.get("exact_duplicate_groups", [])
    result = prepare(root, output, config["seed"], config["num_clients"],
                     config["validation_fraction"], config["test_fraction"],
                     config.get("max_train_per_class"),
                     config.get("max_validation_per_class"),
                     config.get("max_test_per_class"),
                     config.get("split_seed"), config.get("partition_seed"),
                     duplicate_groups=duplicate_groups,
                     extra_dirichlet_alphas=tuple(args.dirichlet_alpha),
                     deduplicate_exact=config.get("deduplicate_exact", False),
                     shared_core_fraction=config.get("shared_core_fraction", 0.0))
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

