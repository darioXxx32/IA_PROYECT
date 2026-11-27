"""Minimal PIL-backed image dataset; avoids a torchvision dependency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class LeafImageDataset(Dataset):
    def __init__(self, dataset_root: Path, manifest_path: Path, image_size: int = 48,
                 indices: list[int] | None = None):
        self.root = dataset_root
        self.rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        if indices is not None:
            self.rows = [self.rows[index] for index in indices]
        self.image_size = image_size
        self._cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        path = self.root / Path(row["path"])
        key = row["path"]
        tensor = self._cache.get(key)
        if tensor is None:
            with Image.open(path) as image:
                image = image.convert("RGB").resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
            self._cache[key] = tensor
        return tensor, int(row["label"])
