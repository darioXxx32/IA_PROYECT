"""Audit class-folder image data without modifying source images."""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_dataset(root: Path, samples_per_class: int = 3, full_validation: bool = False,
                  hash_files: bool = False) -> dict:
    classes = []
    corrupt = []
    extension_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()
    hashes: dict[str, list[str]] = {}
    sample_paths = []
    rng = random.Random(20261107)
    for entry in sorted(os.scandir(root), key=lambda item: item.name):
        if not entry.is_dir():
            continue
        class_dir = Path(entry.path)
        files = [Path(item.path) for item in os.scandir(class_dir)
                 if item.is_file() and Path(item.name).suffix.lower() in IMAGE_SUFFIXES]
        files.sort()
        if full_validation:
            checked = files
        else:
            chosen = rng.sample(files, min(samples_per_class, len(files))) if files else []
            checked = sorted(chosen)
        sample_paths.extend(checked)
        for path in files:
            extension_counts[path.suffix.lower()] += 1
        readable = None
        if full_validation:
            readable = 0
        for path in checked:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dimension_counts[f"{image.width}x{image.height}"] += 1
                if full_validation:
                    readable += 1
                if hash_files:
                    import hashlib
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    hashes.setdefault(digest, []).append(path.relative_to(root).as_posix())
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                corrupt.append({"path": path.relative_to(root).as_posix(), "error": str(exc)[:200]})
        classes.append({"name": class_dir.name, "files": len(files), "validated": len(checked),
                        "readable": readable})
    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    return {
        "dataset_root": str(root),
        "class_count": len(classes),
        "image_count": sum(item["files"] for item in classes),
        "readable_image_count": (sum(item["readable"] for item in classes)
                                 if full_validation else None),
        "sampled_readable_count": sum(item["validated"] for item in classes) - len(corrupt),
        "extension_counts": dict(sorted(extension_counts.items())),
        "dimension_counts": dict(dimension_counts.most_common()),
        "classes": classes,
        "corrupt_images": corrupt,
        "exact_duplicate_groups": duplicates,
        "exact_duplicate_file_count": sum(len(group) for group in duplicates) if hash_files else None,
        "hashing_performed": hash_files,
        "validation_scope": "all files" if full_validation else f"first {samples_per_class} images per class",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("federated/results/dataset_audit.json"))
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument("--full-validation", action="store_true", help="Open every image; may take several minutes")
    parser.add_argument("--hash-files", action="store_true", help="Hash every validated image for exact duplicate checks")
    args = parser.parse_args()
    report = audit_dataset(args.dataset, args.samples_per_class, args.full_validation, args.hash_files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "class_count", "image_count", "readable_image_count", "extension_counts",
        "dimension_counts", "corrupt_images", "exact_duplicate_file_count")}, indent=2))
    print(f"Full audit saved to {args.output}")


if __name__ == "__main__":
    main()
