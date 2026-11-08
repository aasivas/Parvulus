"""Datasets for Parvulus dual-view action chunking and flow matching training.
"""

import json
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.action_utils import load_action_scale, normalize_action


def _to_chw_float(img: np.ndarray) -> torch.Tensor:
    """[H, W, 3] uint8 -> [3, H, W] float32 in [-1, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0
    t = t.permute(2, 0, 1)
    return t * 2.0 - 1.0


def _decode_png_bytes(png_bytes: bytes, resolution: int = 256) -> torch.Tensor:
    img = Image.open(BytesIO(png_bytes)).convert("RGB")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.BILINEAR)
    return _to_chw_float(np.array(img))


class OrderedDictCache:
    """Fixed-size LRU cache for parquet episode tables."""

    def __init__(self, maxsize: int = 16):
        from collections import OrderedDict
        self.maxsize = maxsize
        self._d = OrderedDict()

    def get(self, key):
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key]

    def put(self, key, value):
        self._d[key] = value
        self._d.move_to_end(key)
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)


class LiberoDualViewChunkDataset(Dataset):
    """Dataset for Parvulus multi-task flow matching:
    - 256x256 RGB agentview + wristview (6-channel stacked obs)
    - 8-step contiguous normalized action chunk (H=8, 7-dim per step -> [8, 7])
    - Consecutive observation at t+1 for video flow prediction
    - Lookahead observation at t+C (C=4) for receding-horizon consistency loss
    """

    def __init__(
        self,
        root: str,
        resolution: int = 256,
        chunk_size: int = 8,
        replan_stride: int = 4,
        table_cache_size: int = 16,
        action_scale_path: Optional[str] = None,
    ):
        import pyarrow.parquet as pq
        self.pq = pq
        self.root = Path(root)
        self.resolution = resolution
        self.chunk_size = chunk_size
        self.replan_stride = replan_stride
        self.table_cache_size = table_cache_size

        kwargs = {} if action_scale_path is None else {"path": action_scale_path}
        self.action_min, self.action_max = load_action_scale(**kwargs)

        with open(self.root / "meta" / "info.json") as f:
            info = json.load(f)
        self.chunks_size = info["chunks_size"]

        self.tasks: Dict[int, str] = {}
        with open(self.root / "meta" / "tasks.jsonl") as f:
            for line in f:
                row = json.loads(line)
                self.tasks[row["task_index"]] = row["task"]

        self.index: List[Tuple[int, int]] = []
        self.episode_length: Dict[int, int] = {}
        with open(self.root / "meta" / "episodes.jsonl") as f:
            for line in f:
                row = json.loads(line)
                ep_idx, length = row["episode_index"], row["length"]
                self.episode_length[ep_idx] = length
                for start in range(0, length - 1):
                    self.index.append((ep_idx, start))

        self._table_cache = OrderedDictCache(table_cache_size)

    def _episode_path(self, episode_index: int) -> Path:
        chunk = episode_index // self.chunks_size
        return self.root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"

    def _get_table(self, episode_index: int):
        cached = self._table_cache.get(episode_index)
        if cached is not None:
            return cached
        columns = ["image", "wrist_image", "actions", "task_index"]
        table = self.pq.read_table(self._episode_path(episode_index), columns=columns)
        self._table_cache.put(episode_index, table)
        return table

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        ep_idx, start = self.index[idx]
        table = self._get_table(ep_idx)
        length = self.episode_length[ep_idx]

        next_idx = min(start + 1, length - 1)
        c_idx = min(start + self.replan_stride, length - 1)

        chunk_t_indices = [min(start + k, length - 1) for k in range(self.chunk_size)]
        chunk_c_indices = [min(c_idx + k, length - 1) for k in range(self.chunk_size)]

        all_query_indices = sorted(list(set([start, next_idx, c_idx] + chunk_t_indices + chunk_c_indices)))
        rows_by_idx = {i: row for i, row in zip(all_query_indices, table.take(all_query_indices).to_pylist())}

        agent_t = _decode_png_bytes(rows_by_idx[start]["image"]["bytes"], self.resolution)
        wrist_t = _decode_png_bytes(rows_by_idx[start]["wrist_image"]["bytes"], self.resolution)
        obs_t = torch.cat([agent_t, wrist_t], dim=0)

        agent_next = _decode_png_bytes(rows_by_idx[next_idx]["image"]["bytes"], self.resolution)
        wrist_next = _decode_png_bytes(rows_by_idx[next_idx]["wrist_image"]["bytes"], self.resolution)
        obs_next = torch.cat([agent_next, wrist_next], dim=0)

        agent_c = _decode_png_bytes(rows_by_idx[c_idx]["image"]["bytes"], self.resolution)
        wrist_c = _decode_png_bytes(rows_by_idx[c_idx]["wrist_image"]["bytes"], self.resolution)
        obs_c = torch.cat([agent_c, wrist_c], dim=0)

        actions_t_raw = torch.tensor([rows_by_idx[i]["actions"] for i in chunk_t_indices], dtype=torch.float32)
        actions_t = normalize_action(actions_t_raw, self.action_min, self.action_max)

        actions_c_raw = torch.tensor([rows_by_idx[i]["actions"] for i in chunk_c_indices], dtype=torch.float32)
        actions_c = normalize_action(actions_c_raw, self.action_min, self.action_max)

        text = self.tasks[rows_by_idx[start]["task_index"]]

        return {
            "obs_t": obs_t,          # [6, 256, 256]
            "obs_next": obs_next,    # [6, 256, 256]
            "obs_c": obs_c,          # [6, 256, 256]
            "actions_t": actions_t,  # [8, 7]
            "actions_c": actions_c,  # [8, 7]
            "text": text,
        }


class SyntheticLiberoDataset(Dataset):
    """Synthetic lightweight dataset for dry-run verification and hardware smoke tests."""

    def __init__(self, size: int = 128, resolution: int = 256, chunk_size: int = 8):
        self.size = size
        self.resolution = resolution
        self.chunk_size = chunk_size
        self.sample_tasks = [
            "pick up the black bowl and place it on the plate",
            "open the middle drawer of the cabinet",
            "turn on the stove",
            "pick up the alphabet soup and place it in the basket",
        ]
        self.tasks = {i: t for i, t in enumerate(self.sample_tasks)}

    def __len__(self):
        return self.size

    def __getitem__(self, idx: int):
        obs_t = torch.randn(6, self.resolution, self.resolution).clamp(-1.0, 1.0)
        obs_next = (obs_t + 0.05 * torch.randn_like(obs_t)).clamp(-1.0, 1.0)
        obs_c = (obs_t + 0.1 * torch.randn_like(obs_t)).clamp(-1.0, 1.0)
        actions_t = torch.randn(self.chunk_size, 7).clamp(-1.0, 1.0)
        actions_c = torch.cat([actions_t[4:8], torch.randn(4, 7)]).clamp(-1.0, 1.0)
        text = self.sample_tasks[idx % len(self.sample_tasks)]

        return {
            "obs_t": obs_t,
            "obs_next": obs_next,
            "obs_c": obs_c,
            "actions_t": actions_t,
            "actions_c": actions_c,
            "text": text,
        }


def collate_dual_view_chunk(batch: List[dict]) -> dict:
    """Collates a list of dataset items into batched tensors."""
    return {
        "obs_t": torch.stack([b["obs_t"] for b in batch], dim=0),
        "obs_next": torch.stack([b["obs_next"] for b in batch], dim=0),
        "obs_c": torch.stack([b["obs_c"] for b in batch], dim=0),
        "actions_t": torch.stack([b["actions_t"] for b in batch], dim=0),
        "actions_c": torch.stack([b["actions_c"] for b in batch], dim=0),
        "text": [b["text"] for b in batch],
    }
