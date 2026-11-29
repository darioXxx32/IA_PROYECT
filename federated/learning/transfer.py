"""Frozen MobileNetV3 features and a validation-selected classifier."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


ENCODER = "mobilenet_v3_small:IMAGENET1K_V1:features+avgpool"
DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
DINO_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
DINO_ENCODER = f"dinov2_vits14:{DINO_REPO}:cls+mean_patch"
CHANNEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
CHANNEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def save_tensors(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, pending)
    os.replace(pending, path)


def encode(root: Path, rows: list[dict], output: Path, size: int, batch_size: int,
           profile: str = "mobilenetv3") -> dict:
    """Cache the output of an eval-mode encoder. File digests preserve the input snapshot."""
    if profile not in ("mobilenetv3", "dinov2"):
        raise ValueError(f"Unknown encoder profile: {profile}")
    is_dino = profile == "dinov2"
    if is_dino and size % 14:
        raise ValueError("DINOv2 image size must be a multiple of its 14-pixel patch size")
    key = {
        "encoder": DINO_ENCODER if is_dino else ENCODER,
        "image_size": size,
        "dataset": str(root.resolve()),
        "rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    url = DINO_URL if is_dino else weights.url
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if output.is_file():
        saved = torch.load(output, map_location="cpu", weights_only=True)
        if saved["key"] != key:
            raise ValueError(f"Cache {output} belongs to another set of images or encoder settings")
        if is_dino and saved["weights_sha256"] != DINO_SHA256:
            raise ValueError(f"Unexpected DINOv2 weights fingerprint in {output}")
        if checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != saved["weights_sha256"]:
            raise ValueError(f"Encoder weights changed since writing {output}")
        current_digests = [hashlib.sha256((root / row["path"]).read_bytes()).hexdigest() for row in rows]
        if current_digests != saved["image_sha256"]:
            raise ValueError(f"Image contents changed since writing {output}. Start with a fresh output directory.")
        return saved
    if is_dino:
        encoder = torch.hub.load(DINO_REPO, "dinov2_vits14", pretrained=False,
                                 trust_repo=True, skip_validation=True)
        encoder.load_state_dict(torch.hub.load_state_dict_from_url(url, weights_only=True))
    else:
        encoder = mobilenet_v3_small(weights=weights)
    encoder.eval()
    encoder.requires_grad_(False)
    weights_fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if is_dino and weights_fingerprint != DINO_SHA256:
        raise ValueError("DINOv2 weights differ from the recorded research checkpoint")
    if not is_dino and not weights_fingerprint.startswith("047dcff4"):
        raise ValueError("The cached ImageNet weights differ from the published checksum prefix")
    chunks, hashes = [], []
    start_time = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                raw = (root / row["path"]).read_bytes()
                hashes.append(hashlib.sha256(raw).hexdigest())
                with Image.open(io.BytesIO(raw)) as image:
                    rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
                    images.append((pixels - CHANNEL_MEAN) / CHANNEL_STD)
            batch = torch.stack(images)
            if is_dino:
                tokens = encoder.forward_features(batch)
                features = torch.cat((tokens["x_norm_clstoken"],
                                      tokens["x_norm_patchtokens"].mean(dim=1)), dim=1)
            else:
                features = encoder.avgpool(encoder.features(batch)).flatten(1)
            chunks.append(features)
            if len(chunks) % 20 == 0:
                print(f"{output.stem}: encoded {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    saved = {
        "key": key, "feature_vectors": torch.cat(chunks),
        "labels": torch.tensor([row["label"] for row in rows]), "image_sha256": hashes,
        "weights_sha256": weights_fingerprint, "encoder_seconds": perf_counter() - start_time,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_tensors(output, saved)
    print(f"{output.stem}: encoded {len(rows)} rows in {saved['encoder_seconds']:.1f}s", flush=True)
    return saved


def build_head(n_features: int, n_classes: int, hidden: int, dropout: float) -> nn.Module:
    """Both candidates use per-example normalization, with no statistics shared across farms."""
    norm = nn.LayerNorm(n_features, elementwise_affine=False)
    if hidden:
        return nn.Sequential(norm, nn.Linear(n_features, hidden), nn.GELU(),
                             nn.Dropout(dropout), nn.Linear(hidden, n_classes))
    return nn.Sequential(norm, nn.Linear(n_features, n_classes))
