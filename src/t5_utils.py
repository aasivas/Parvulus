"""Utilities for loading and decoding precomputed 512-dim T5 and 256-dim projected embeddings."""

import base64
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch

DEFAULT_EMBEDDINGS_PATH = Path(__file__).resolve().parent.parent / "assets" / "projected_embeddings_libero_40.json"


def decode_t5_base64_to_numpy(b64_str: str) -> np.ndarray:
    """Decodes a base64-encoded float32 vector back into a 1D float32 NumPy array."""
    raw_bytes = base64.b64decode(b64_str)
    return np.frombuffer(raw_bytes, dtype=np.float32)


def decode_t5_base64_to_torch(
    b64_str: str,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """Decodes a base64-encoded float32 vector back into a 1D float32 PyTorch tensor."""
    arr = decode_t5_base64_to_numpy(b64_str)
    return torch.from_numpy(arr.copy()).to(device)


def load_t5_embeddings(
    json_path: Union[str, Path] = DEFAULT_EMBEDDINGS_PATH,
    as_torch: bool = True,
    device: Union[str, torch.device] = "cpu",
    embedding_key: Optional[str] = None,
) -> Dict[str, Union[torch.Tensor, np.ndarray]]:
    """Loads precomputed T5 embeddings (raw 512-dim or projected 256-dim) from JSON file.

    Args:
        json_path: Path to the exported JSON file.
        as_torch: If True, returns torch.Tensor objects; if False, returns np.ndarray objects.
        device: Device to place tensors on if as_torch is True.
        embedding_key: Optional explicit key to read from ('embeddings', 'embeddings_raw_512',
                       or 'embeddings_projected_256').

    Returns:
        Dictionary mapping task_desc -> embedding vector (float32).
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Embeddings file not found at: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    if embedding_key and embedding_key in data:
        raw_dict = data[embedding_key]
    else:
        raw_dict = data.get("embeddings", data)

    output_dict = {}
    for task_desc, val in raw_dict.items():
        if task_desc.startswith("_"):
            continue
        if isinstance(val, dict):
            b64_str = val.get("t5_embed", val.get("t5_embed_projected", val.get("t5_embed_raw")))
        else:
            b64_str = val

        if as_torch:
            output_dict[task_desc] = decode_t5_base64_to_torch(b64_str, device=device)
        else:
            output_dict[task_desc] = decode_t5_base64_to_numpy(b64_str)

    return output_dict


def load_projected_embeddings(
    json_path: Union[str, Path] = DEFAULT_EMBEDDINGS_PATH,
    as_torch: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Union[torch.Tensor, np.ndarray]]:
    """Convenience helper to load 256-dim projected embeddings."""
    return load_t5_embeddings(json_path=json_path, as_torch=as_torch, device=device)
