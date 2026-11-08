"""Text encoder module for language conditioning in Parvulus.

Uses a frozen T5-small encoder tower with mean pooling and a trainable 2-layer MLP
projection head (512 -> 256).
"""

import abc
import os
from typing import Dict, Sequence

import torch
import torch.nn as nn

# Default to offline if weights are pre-downloaded, but can fetch if needed
if "HF_HUB_OFFLINE" not in os.environ and "HF_DATASETS_OFFLINE" not in os.environ:
    os.environ.setdefault("HF_HUB_OFFLINE", "0")


class TextEncoder(nn.Module, abc.ABC):
    """Interface for text-conditioning encoders."""

    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_dim = cond_dim

    @abc.abstractmethod
    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        """texts: list[str] of length B -> pooled embedding [B, cond_dim]."""
        raise NotImplementedError


class T5TextEncoder(TextEncoder):
    """Wraps a frozen HuggingFace T5-small encoder tower with a trainable projection head.

    Mean-pools the last hidden states over non-padding tokens to produce a [B, 512] vector,
    then projects through a 2-layer MLP to [B, cond_dim] (cond_dim=256).
    """

    def __init__(
        self,
        cond_dim: int = 256,
        model_name: str = "google-t5/t5-small",
        revision: str = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
        freeze_backbone: bool = True,
    ):
        super().__init__(cond_dim)
        from transformers import AutoTokenizer, T5EncoderModel

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.t5 = T5EncoderModel.from_pretrained(model_name, revision=revision)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.t5.requires_grad_(False)
            self.t5.eval()

        d_model = self.t5.config.d_model  # 512 for t5-small
        self.proj = nn.Sequential(
            nn.Linear(d_model, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self._embed_cache: Dict[str, torch.Tensor] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.t5.eval()
        return self

    def _mean_pool(self, last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask = attn_mask.unsqueeze(-1).to(last_hidden.dtype)  # [B, T, 1]
        summed = (last_hidden * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1e-6)
        return summed / count

    def _t5_embed(self, texts: Sequence[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        tokens = self.tokenizer(
            list(texts), padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        out = self.t5(**tokens).last_hidden_state
        return self._mean_pool(out, tokens["attention_mask"])

    def _t5_embed_cached(self, texts: Sequence[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        missing = [t for t in dict.fromkeys(texts) if t not in self._embed_cache]
        if missing:
            with torch.no_grad():
                embeds = self._t5_embed(missing)
            for t, e in zip(missing, embeds):
                self._embed_cache[t] = e.detach()
        return torch.stack([self._embed_cache[t] for t in texts], dim=0).to(device)

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        if self.freeze_backbone:
            embeds = self._t5_embed_cached(texts)
        else:
            embeds = self._t5_embed(texts)
        return self.proj(embeds)


def build_text_encoder(name: str = "t5", cond_dim: int = 256, **kwargs) -> TextEncoder:
    if name == "t5":
        return T5TextEncoder(cond_dim=cond_dim, **kwargs)
    raise ValueError(f"Unknown text encoder: {name}")
