"""Compact, non-pickle model-state envelope for RabbitMQ messages."""
from __future__ import annotations

import io
import json
import struct

import numpy as np
import torch


def encode_state(metadata: dict, state: dict[str, torch.Tensor]) -> bytes:
    buffer = io.BytesIO()
    arrays = {f"p{index}": value.detach().cpu().numpy()
              for index, value in enumerate(state.values())}
    header = dict(metadata)
    header["state_keys"] = list(state.keys())
    np.savez_compressed(buffer, **arrays)
    metadata_bytes = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return struct.pack("!I", len(metadata_bytes)) + metadata_bytes + buffer.getvalue()


def decode_state(message: bytes) -> tuple[dict, dict[str, torch.Tensor]]:
    if len(message) < 4:
        raise ValueError("message is shorter than the envelope header")
    metadata_size = struct.unpack("!I", message[:4])[0]
    if metadata_size <= 0 or metadata_size > len(message) - 4:
        raise ValueError("invalid metadata length")
    metadata = json.loads(message[4:4 + metadata_size].decode("utf-8"))
    keys = metadata.pop("state_keys", None)
    if not isinstance(keys, list) or not keys:
        raise ValueError("state key list is missing")
    with np.load(io.BytesIO(message[4 + metadata_size:]), allow_pickle=False) as archive:
        if set(archive.files) != {f"p{i}" for i in range(len(keys))}:
            raise ValueError("state tensor entries do not match the key list")
        state = {key: torch.from_numpy(archive[f"p{i}"].copy()) for i, key in enumerate(keys)}
    return metadata, state
