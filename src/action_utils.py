"""Per-dimension min-max normalization for the 7-DoF LIBERO action vector:
(dx, dy, dz, drot_x, drot_y, drot_z, gripper), mapping each dimension independently to [-1, 1].
"""

import json
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

DEFAULT_SCALE_PATH = Path(__file__).resolve().parent.parent / "assets" / "action_scale.json"


def load_action_scale(
    path: Optional[Union[str, Path]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads action scale min/max bounds from JSON file."""
    scale_file = Path(path) if path is not None else DEFAULT_SCALE_PATH
    if scale_file.exists():
        with open(scale_file, "r") as f:
            d = json.load(f)
        return torch.tensor(d["min"], dtype=torch.float32), torch.tensor(d["max"], dtype=torch.float32)
    else:
        # Fallback to standard physical bounds for LIBERO 7-DoF actions
        min_val = torch.tensor([-0.9375, -0.9375, -0.9375, -0.2582, -0.375, -0.3675, -1.0], dtype=torch.float32)
        max_val = torch.tensor([0.9375, 0.9375, 0.9375, 0.3557, 0.375, 0.375, 1.0], dtype=torch.float32)
        return min_val, max_val


def normalize_action(
    raw: torch.Tensor,
    min_: torch.Tensor,
    max_: torch.Tensor,
) -> torch.Tensor:
    """raw: [..., action_dim] in dataset units -> [-1, 1] per dimension."""
    min_ = min_.to(raw.device)
    max_ = max_.to(raw.device)
    span = (max_ - min_).clamp(min=1e-8)
    return 2.0 * (raw - min_) / span - 1.0


def denormalize_action(
    scaled: torch.Tensor,
    min_: torch.Tensor,
    max_: torch.Tensor,
) -> torch.Tensor:
    """scaled: [..., action_dim] in [-1, 1] -> back to physical robot units."""
    min_ = min_.to(scaled.device)
    max_ = max_.to(scaled.device)
    span = max_ - min_
    return (scaled + 1.0) / 2.0 * span + min_
