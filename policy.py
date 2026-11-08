"""Clean User-Facing Python Inference API for the Parvulus World Action Model.

Executes discrete 8-step open-loop action chunks (replan_stride=8).
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from src.action_utils import DEFAULT_SCALE_PATH, denormalize_action, load_action_scale
from src.models.parvulus import ParvulusFlowModel, OptimizedKVCacheModel
from src.text_encoder import build_text_encoder
from src.t5_utils import load_projected_embeddings


class ParvulusPolicy:
    """Parvulus Dual-View Flow Matching Policy Client."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        scale_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        replan_stride: int = 8,
        num_ode_steps: int = 10,
        resolution: int = 256,
        flip_convention: bool = True,
        use_kv_cache: bool = True,
        state_dict: Optional[dict] = None,
    ):
        """Initializes the Parvulus policy.

        Args:
            checkpoint_path: Path to model weights (.pt).
            scale_path: Path to action normalization scale JSON.
            device: 'cuda', 'cpu', 'xpu', or 'auto'.
            replan_stride: Discrete action chunk execution stride (default: 8).
            num_ode_steps: Number of flow matching ODE integration steps (default: 10).
            resolution: Visual resolution (default: 256x256).
            flip_convention: If True, flips incoming images [::-1, ::-1] for Robosuite/MuJoCo.
            use_kv_cache: If True, uses accelerated cross-attention KV caching (<10ms).
            state_dict: Optional in-memory state dictionary.
        """
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                self.device = torch.device("xpu:0")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.replan_stride = replan_stride
        self.num_ode_steps = num_ode_steps
        self.resolution = resolution
        self.flip_convention = flip_convention
        self.use_kv_cache = use_kv_cache

        self.action_min, self.action_max = load_action_scale(scale_path)
        self.action_min = self.action_min.to(self.device)
        self.action_max = self.action_max.to(self.device)

        self.model = ParvulusFlowModel(
            base_channels=48,
            channel_mults=(1, 2, 2, 4),
            num_res_blocks=1,
            cond_dim=256,
            action_dim=7,
            chunk_size=8,
            use_video_decoder=False,
            use_self_decoder=False,
            use_change_decoder=False,
        ).to(self.device)

        if checkpoint_path is not None or state_dict is not None:
            self._load_weights(checkpoint_path, state_dict)

        if self.use_kv_cache:
            self.fast_model = OptimizedKVCacheModel(self.model, num_ode_steps=num_ode_steps).to(self.device)
        else:
            self.fast_model = None

        self.text_encoder = None
        self.projected_embeddings = {}
        emb_path = PACKAGE_DIR / "assets" / "projected_embeddings_libero_40.json"
        if emb_path.exists():
            try:
                self.projected_embeddings = load_projected_embeddings(emb_path, as_torch=True, device=self.device)
            except Exception:
                pass

        self.current_task_desc: Optional[str] = None
        self.current_text_emb: Optional[torch.Tensor] = None
        self.action_queue: List[np.ndarray] = []

    def _load_weights(self, checkpoint_path: Optional[Union[str, Path]], state_dict: Optional[dict] = None):
        if state_dict is None:
            ckpt_path = Path(checkpoint_path)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            state_dict = ckpt.get("ema_model_state_dict", ckpt.get("model_state_dict", ckpt))

        cleaned_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        missing, unexpected = self.model.load_state_dict(cleaned_sd, strict=False)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = "checkpoints/parvulus/step_80000.pt",
        **kwargs,
    ) -> "ParvulusPolicy":
        """Factory method to load policy from checkpoint path."""
        ckpt_p = Path(model_name_or_path)
        if not ckpt_p.exists():
            candidates = [
                PACKAGE_DIR / model_name_or_path,
                PACKAGE_DIR / "checkpoints" / "step_80000.pt",
            ]
            for cand in candidates:
                if cand.exists():
                    ckpt_p = cand
                    break

        return cls(checkpoint_path=str(ckpt_p), **kwargs)

    def _get_text_embedding(self, instruction: str) -> torch.Tensor:
        """Retrieves or computes 256-dim conditioning embedding for instruction."""
        if instruction in self.projected_embeddings:
            return self.projected_embeddings[instruction].to(self.device)

        if self.text_encoder is None:
            self.text_encoder = build_text_encoder("t5", cond_dim=256).to(self.device)
            # Try to load projection head weights from loaded model if present
            if hasattr(self.model, "text_encoder") and self.model.text_encoder is not None:
                self.text_encoder.proj.load_state_dict(self.model.text_encoder.proj.state_dict())

        emb = self.text_encoder([instruction]).squeeze(0)
        self.projected_embeddings[instruction] = emb
        return emb

    def _preprocess_images(self, agent_img: np.ndarray, wrist_img: np.ndarray) -> torch.Tensor:
        """[256, 256, 3] RGB uint8 -> [1, 6, 256, 256] float32 in [-1, 1]."""
        if self.flip_convention:
            agent_img = np.ascontiguousarray(agent_img[::-1, ::-1])
            wrist_img = np.ascontiguousarray(wrist_img[::-1, ::-1])

        if agent_img.shape[0] != self.resolution or agent_img.shape[1] != self.resolution:
            agent_img = np.array(Image.fromarray(agent_img).resize((self.resolution, self.resolution), Image.BILINEAR))
        if wrist_img.shape[0] != self.resolution or wrist_img.shape[1] != self.resolution:
            wrist_img = np.array(Image.fromarray(wrist_img).resize((self.resolution, self.resolution), Image.BILINEAR))

        agent_t = torch.from_numpy(agent_img).float().permute(2, 0, 1) / 255.0 * 2.0 - 1.0
        wrist_t = torch.from_numpy(wrist_img).float().permute(2, 0, 1) / 255.0 * 2.0 - 1.0
        obs = torch.cat([agent_t, wrist_t], dim=0).unsqueeze(0).to(self.device)
        return obs

    def reset(self, task_description: Optional[str] = None):
        """Resets policy state at the start of a rollout episode."""
        self.action_queue.clear()

        if task_description is not None:
            self.current_task_desc = task_description
            self.current_text_emb = self._get_text_embedding(task_description)

    @torch.no_grad()
    def predict_chunk(
        self,
        agentview_image: np.ndarray,
        wristview_image: np.ndarray,
        task_description: Optional[str] = None,
    ) -> np.ndarray:
        """Predicts an 8-step continuous action chunk [8, 7] in physical robot units."""
        if task_description is not None:
            self.current_task_desc = task_description
            self.current_text_emb = self._get_text_embedding(task_description)

        if self.current_text_emb is None:
            raise ValueError("Task description not specified. Call policy.reset('task description') first.")

        obs = self._preprocess_images(agentview_image, wristview_image)
        text_emb = self.current_text_emb.unsqueeze(0)

        if self.fast_model is not None:
            scaled_chunk = self.fast_model(obs, text_emb)
        else:
            scaled_chunk = self.model.predict_action_chunk(obs, text_emb, num_ode_steps=self.num_ode_steps)

        actions = denormalize_action(scaled_chunk.squeeze(0), self.action_min, self.action_max)
        return actions.cpu().numpy()

    def step(
        self,
        agentview_image: np.ndarray,
        wristview_image: np.ndarray,
        task_description: Optional[str] = None,
    ) -> np.ndarray:
        """Universal closed-loop robot step function. Returns a single 7-DoF action vector [7]."""
        if task_description is not None and self.current_text_emb is None:
            self.reset(task_description)

        if len(self.action_queue) == 0:
            chunk = self.predict_chunk(agentview_image, wristview_image)
            self.action_queue.extend([chunk[i] for i in range(min(self.replan_stride, len(chunk)))])
        return self.action_queue.pop(0)
