"""Structured corruptions for dual-view observations, used for fault-tolerant visual robustness.

Targets physical deployment failure modes (sensor noise, lighting drift, localized occlusions,
camera vibrations, and wrist-camera motion blur).
"""

import random
import torch
import torchvision.transforms.functional as TF


def _gaussian_noise(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Additive Gaussian perturbation on [-1, 1] normalized images."""
    return (img + torch.randn_like(img) * sigma).clamp(-1, 1)


def _hue_shift_3ch(img: torch.Tensor, factor: float) -> torch.Tensor:
    """Hue adjustment on a 3-channel [-1, 1] image."""
    img01 = (img.clamp(-1, 1) + 1.0) / 2.0
    shifted = TF.adjust_hue(img01, factor)
    return shifted * 2.0 - 1.0


def _hue_shift(img: torch.Tensor, factor: float) -> torch.Tensor:
    """Hue adjustment on [C, H, W] image (C=3 or C=6)."""
    if img.shape[0] == 6:
        agent = _hue_shift_3ch(img[0:3], factor)
        wrist = _hue_shift_3ch(img[3:6], factor)
        return torch.cat([agent, wrist], dim=0)
    return _hue_shift_3ch(img, factor)


def _blackout_boxes(img: torch.Tensor, num_boxes: int, max_frac: float = 0.25) -> torch.Tensor:
    """Cutout / blackout occlusion boxes modeling gripper/arm occlusions."""
    img = img.clone()
    c, h, w = img.shape
    for _ in range(num_boxes):
        bh = max(2, int(h * random.uniform(0.05, max_frac)))
        bw = max(2, int(w * random.uniform(0.05, max_frac)))
        y0 = random.randint(0, h - bh)
        x0 = random.randint(0, w - bw)
        if c == 6 and random.random() < 0.5:
            img[0:3, y0 : y0 + bh, x0 : x0 + bw] = 0.0
        elif c == 6:
            img[3:6, y0 : y0 + bh, x0 : x0 + bw] = 0.0
        else:
            img[:, y0 : y0 + bh, x0 : x0 + bw] = 0.0
    return img


def _translate(img: torch.Tensor, max_shift: int = 16) -> torch.Tensor:
    """Small affine translation modeling camera vibration / calibration jitter."""
    dx = random.randint(-max_shift, max_shift)
    dy = random.randint(-max_shift, max_shift)
    return TF.affine(img, angle=0.0, translate=[dx, dy], scale=1.0, shear=0.0, fill=0.0)


def _motion_blur(img: torch.Tensor, kernel_size: int = 7) -> torch.Tensor:
    """Simulates fast manipulator sweep / motion blur on wrist camera."""
    kernel = torch.zeros((1, 1, kernel_size, kernel_size), device=img.device, dtype=img.dtype)
    kernel[0, 0, kernel_size // 2, :] = 1.0 / kernel_size
    pad = kernel_size // 2
    c = img.shape[0]
    kernel = kernel.repeat(c, 1, 1, 1)
    img_padded = torch.nn.functional.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    blurred = torch.nn.functional.conv2d(img_padded, kernel, groups=c).squeeze(0)
    return blurred.clamp(-1, 1)


CORRUPTION_TYPES = ("noise", "hue", "blackout", "translate", "blur")


def corrupt_frame(frames: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
    """frames: [B, C, H, W] in [-1, 1] (where C=6 for stacked agent+wrist).
    Per example, with probability `prob` applies structured physical corruptions."""
    out = []
    for i in range(frames.shape[0]):
        img = frames[i]
        if random.random() < prob:
            kind = random.choice(CORRUPTION_TYPES)
            if kind == "noise":
                img = _gaussian_noise(img, sigma=random.uniform(0.05, 0.30))
            elif kind == "hue":
                img = _hue_shift(img, factor=random.uniform(-0.5, 0.5))
            elif kind == "blackout":
                img = _blackout_boxes(img, num_boxes=random.randint(1, 3), max_frac=0.25)
            elif kind == "translate":
                img = _translate(img, max_shift=16)
            elif kind == "blur":
                if img.shape[0] >= 6:
                    agent = img[0:3]
                    wrist = _motion_blur(img[3:6], kernel_size=random.choice([5, 7, 9]))
                    img = torch.cat([agent, wrist], dim=0)
                else:
                    img = _motion_blur(img, kernel_size=random.choice([5, 7, 9]))
        out.append(img)
    return torch.stack(out)
