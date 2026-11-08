#!/usr/bin/env python3
"""Unified Training Script for Parvulus World Action Model:
- Dual-View 256x256 Convolutional Hierarchy + Intermediate Cross-View Fusion (CVMixer)
- 4-Layer Continuous Action Chunk Flow Matching Decoder (H=8, C=4)
- Detachable Auxiliary Decoders (Video, Denoising Self-Reconstruction, Motion Change)
- Option A Instantaneous Flow Consistency Regularization
- Warmup-Stable-Decay (WSD) Learning Rate Schedule
- Polyak EMA Shadow Model Tracking (beta = 0.9995)
- Multi-GPU Distributed Data Parallel (DDP) & Mixed Precision (AMP)
"""

import argparse
import contextlib
import math
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from src.augment import corrupt_frame
from src.dataset import (
    LiberoDualViewChunkDataset,
    SyntheticLiberoDataset,
    collate_dual_view_chunk,
)
from src.models.parvulus import ParvulusFlowModel
from src.text_encoder import build_text_encoder


def parse_args():
    parser = argparse.ArgumentParser(description="Train Parvulus World Action Model")
    parser.add_argument("--data_dir", type=str, default="data/libero_hf", help="Path to LIBERO dataset")
    parser.add_argument("--output_dir", type=str, default="checkpoints/parvulus", help="Output directory for checkpoints")
    parser.add_argument("--log_dir", type=str, default="runs/parvulus", help="TensorBoard log directory")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-GPU micro-batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="Minimum learning rate")
    parser.add_argument("--warmup_from_lr", type=float, default=None, help="Initial LR for stage-2 micro-warmup")
    parser.add_argument("--start_step", type=int, default=0, help="Start step when resuming or annealing")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_steps", type=int, default=70000, help="Total training steps")
    parser.add_argument("--warmup_steps", type=int, default=2000, help="Warmup steps")
    parser.add_argument("--decay_steps", type=int, default=20000, help="Decay steps")
    parser.add_argument("--save_interval", type=int, default=5000, help="Checkpoint save interval")
    parser.add_argument("--log_interval", type=int, default=50, help="Logging interval")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max gradient norm")
    parser.add_argument("--lambda_consist", type=float, default=0.5, help="Consistency loss weight")
    parser.add_argument("--lambda_video", type=float, default=0.5, help="Video flow loss weight")
    parser.add_argument("--lambda_self", type=float, default=0.1, help="Self-reconstruction loss weight")
    parser.add_argument("--lambda_change", type=float, default=0.1, help="Motion change loss weight")
    parser.add_argument("--use_ema", action="store_true", default=True, help="Enable Polyak EMA model shadow")
    parser.add_argument("--ema_decay", type=float, default=0.9995, help="EMA decay factor")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--synthetic_data", action="store_true", help="Run with synthetic dataset for smoke tests")
    return parser.parse_args()


class EMAModel:
    """Exponential Moving Average (EMA) shadow model for policy stabilization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            self.shadow[name] = param.data.clone().detach()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            cleaned_k = k.replace("module.", "").replace("_orig_mod.", "")
            if cleaned_k in self.shadow:
                self.shadow[cleaned_k].copy_(v)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_learning_rate(
    step: int,
    max_steps: int,
    warmup_steps: int,
    decay_steps: int,
    base_lr: float,
    min_lr: float,
    start_step: int = 0,
    start_lr: float = None,
) -> float:
    """Unified WSD (Warmup-Stable-Decay) and Continual Annealing schedule."""
    if start_step > 0 and start_lr is not None and step >= start_step:
        if step < start_step + warmup_steps:
            progress = float(step - start_step) / float(max(1, warmup_steps))
            return start_lr + (base_lr - start_lr) * progress
        decay_start = start_step + warmup_steps
        decay_len = max_steps - decay_start
        progress = float(step - decay_start) / float(max(1, decay_len))
        progress = min(1.0, max(0.0, progress))
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (base_lr - min_lr) * cosine_factor

    if step < warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    decay_start = max_steps - decay_steps
    if step < decay_start:
        return base_lr
    progress = float(step - decay_start) / float(max(1, decay_steps))
    progress = min(1.0, max(0.0, progress))
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine_factor


def main():
    args = parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    is_distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_distributed:
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Set identical seed across ranks for deterministic model architecture and text projection init
    set_seed(args.seed)

    effective_batch_size = args.batch_size * args.grad_accum_steps * world_size
    if rank == 0:
        print("=" * 70)
        print("  PARVULUS 10M-SCALE WORLD ACTION MODEL TRAINING")
        print(f"  - Device: {device} | Distributed: {is_distributed} (World Size: {world_size})")
        print(f"  - Micro-Batch: {args.batch_size} | Accum Steps: {args.grad_accum_steps} | Effective Batch: {effective_batch_size}")
        print(f"  - Max Steps: {args.max_steps} | LR: {args.lr:.2e} -> Min LR: {args.min_lr:.2e}")
        print(f"  - Loss Weights: Act=1.0 | Consist={args.lambda_consist} | Vid={args.lambda_video} | Self={args.lambda_self} | Chg={args.lambda_change}")
        print("=" * 70)
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(args.log_dir) if SummaryWriter is not None else None
    else:
        writer = None

    if args.synthetic_data or not Path(args.data_dir).exists():
        if rank == 0:
            print("[Rank 0] Using SyntheticLiberoDataset for dry-run verification.")
        dataset = SyntheticLiberoDataset(size=256, resolution=256, chunk_size=8)
    else:
        if rank == 0:
            print(f"[Rank 0] Loading LIBERO dataset from {args.data_dir}...")
        dataset = LiberoDualViewChunkDataset(
            root=args.data_dir,
            resolution=256,
            chunk_size=8,
            replan_stride=4,
        )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_dual_view_chunk,
        drop_last=True,
    )

    text_encoder = build_text_encoder("t5", cond_dim=256).to(device)
    for param in text_encoder.parameters():
        param.requires_grad = False
    text_encoder.eval()

    model = ParvulusFlowModel(
        base_channels=48,
        channel_mults=(1, 2, 2, 4),
        num_res_blocks=1,
        cond_dim=256,
        action_dim=7,
        chunk_size=8,
        text_encoder=text_encoder,
        use_video_decoder=True,
        use_self_decoder=True,
        use_change_decoder=True,
    ).to(device)

    # Pre-cache unique task text embeddings
    unique_texts = sorted(list(set(dataset.tasks.values())))
    if rank == 0:
        print(f"[Rank 0] Pre-caching text embeddings for {len(unique_texts)} unique tasks...")
    text_cache = {}
    with torch.no_grad():
        for txt in unique_texts:
            text_cache[txt] = model.text_encoder([txt]).squeeze(0)
        if "" not in text_cache:
            text_cache[""] = model.text_encoder([""]).squeeze(0)

    if rank == 0:
        total_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Rank 0] Model initialized from scratch with {total_p / 1e6:.2f}M trainable parameters.")

    raw_model = model
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        raw_model = model.module

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    ema = EMAModel(raw_model, decay=args.ema_decay) if (args.use_ema and rank == 0) else None

    # Optional checkpoint resumption
    global_step = 0
    accum_step = 0
    if args.resume:
        if rank == 0:
            print(f"[Rank 0] Resuming model and optimizer from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ema is not None and "ema_model_state_dict" in ckpt and ckpt["ema_model_state_dict"] is not None:
            ema.load_state_dict(ckpt["ema_model_state_dict"])
            if rank == 0:
                print(f"[Rank 0] Restored EMA shadow weights from checkpoint.")
        global_step = ckpt.get("step", 0)
        accum_step = global_step * args.grad_accum_steps
        if rank == 0:
            print(f"[Rank 0] Successfully resumed from step {global_step}!")

    epoch = 0
    running_loss = 0.0
    running_act = 0.0
    running_cons = 0.0
    running_vid = 0.0
    running_self = 0.0
    running_change = 0.0

    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    while global_step < args.max_steps:
        if is_distributed and sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        for batch in loader:
            accum_step += 1
            is_accumulating = (accum_step % args.grad_accum_steps != 0)
            sync_context = model.no_sync() if (is_distributed and is_accumulating) else contextlib.nullcontext()

            obs_t_clean = batch["obs_t"].to(device, non_blocking=True)       # [B, 6, 256, 256]
            obs_next = batch["obs_next"].to(device, non_blocking=True)       # [B, 6, 256, 256]
            obs_c_clean = batch["obs_c"].to(device, non_blocking=True)       # [B, 6, 256, 256]
            actions_t = batch["actions_t"].to(device, non_blocking=True)     # [B, 8, 7]
            actions_c = batch["actions_c"].to(device, non_blocking=True)     # [B, 8, 7]
            texts = batch["text"]

            # Apply structured visual corruptions to input observation with p=0.5
            obs_t_corrupt = corrupt_frame(obs_t_clean, prob=0.5)

            # Pre-computed text embeddings lookup
            text_emb = torch.stack([text_cache[t] for t in texts]).to(device, non_blocking=True)

            b = obs_t_clean.shape[0]

            # Sample Action Flow noise and timesteps
            action_sigma = torch.rand(b, device=device)                         # [B] in [0, 1]
            z_0_t = torch.randn(b, 8, 7, device=device)                         # [B, 8, 7]
            z_sigma_t = (1.0 - action_sigma[:, None, None]) * z_0_t + action_sigma[:, None, None] * actions_t
            target_action_flow = actions_t - z_0_t                              # [B, 8, 7]

            # Coupled noise for chunk c (t+4): first 4 steps of z_0_c equal last 4 steps of z_0_t
            z_0_c = torch.cat([z_0_t[:, 4:8], torch.randn(b, 4, 7, device=device)], dim=1)
            z_sigma_c = (1.0 - action_sigma[:, None, None]) * z_0_c + action_sigma[:, None, None] * actions_c

            # Video Flow noise and timesteps
            video_tau = torch.rand(b, device=device)                            # [B] in [0, 1]
            x_0 = torch.randn_like(obs_next)                                    # [B, 6, 256, 256]
            next_target_flow = (1.0 - video_tau[:, None, None, None]) * x_0 + video_tau[:, None, None, None] * obs_next
            target_video_flow = obs_next - x_0

            # Batch obs_t and obs_c together for ONE single forward pass
            obs_joint = torch.cat([obs_t_corrupt, obs_c_clean], dim=0)          # [2B, 6, 256, 256]
            z_sigma_joint = torch.cat([z_sigma_t, z_sigma_c], dim=0)            # [2B, 8, 7]
            action_sigma_joint = torch.cat([action_sigma, action_sigma], dim=0) # [2B]
            text_emb_joint = torch.cat([text_emb, text_emb], dim=0)             # [2B, cond_dim]

            with sync_context:
                autocast_context = torch.amp.autocast('cuda', dtype=amp_dtype) if device.type == 'cuda' else contextlib.nullcontext()
                with autocast_context:
                    out = model(
                        obs_input=obs_joint,
                        z_sigma=z_sigma_joint,
                        action_sigma=action_sigma_joint,
                        next_target=next_target_flow,
                        video_tau=video_tau,
                        text_emb=text_emb_joint,
                        primary_batch_size=b,
                        compute_action=True,
                        compute_video=True,
                        compute_self_recon=True,
                        compute_change=True,
                    )

                    act_flow_t = out.action_flow[:b]
                    act_flow_c = out.action_flow[b:]

                    l_action = F.mse_loss(act_flow_t, target_action_flow)
                    l_video = F.mse_loss(out.video_flow, target_video_flow)
                    l_self = F.mse_loss(out.self_recon, obs_t_clean)
                    target_change = torch.abs(obs_next - obs_t_clean)[:, 0:2]
                    l_change = F.mse_loss(out.change_pred, target_change)

                    # Option A instantaneous flow consistency loss
                    hat_A_t = z_sigma_t + (1.0 - action_sigma[:, None, None]) * act_flow_t
                    hat_A_c = z_sigma_c + (1.0 - action_sigma[:, None, None]) * act_flow_c
                    l_consist = F.mse_loss(hat_A_t[:, 4:8], hat_A_c[:, 0:4])

                    loss = (
                        l_action
                        + args.lambda_consist * l_consist
                        + args.lambda_video * l_video
                        + args.lambda_self * l_self
                        + args.lambda_change * l_change
                    ) / args.grad_accum_steps

                loss.backward()

            running_loss += loss.item() * args.grad_accum_steps
            running_act += l_action.item()
            running_cons += l_consist.item()
            running_vid += l_video.item()
            running_self += l_self.item()
            running_change += l_change.item()

            if accum_step % args.grad_accum_steps == 0:
                global_step += 1

                lr = get_learning_rate(
                    global_step,
                    max_steps=args.max_steps,
                    warmup_steps=args.warmup_steps,
                    decay_steps=args.decay_steps,
                    base_lr=args.lr,
                    min_lr=args.min_lr,
                    start_step=args.start_step,
                    start_lr=args.warmup_from_lr,
                )
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)

                optimizer.step()
                optimizer.zero_grad()

                if ema is not None:
                    ema.update(raw_model)

                if rank == 0 and (global_step % args.log_interval == 0 or global_step == 1):
                    divisor = 1 if global_step == 1 else args.log_interval
                    avg_loss = running_loss / divisor / args.grad_accum_steps
                    avg_act = running_act / divisor
                    avg_cons = running_cons / divisor
                    avg_vid = running_vid / divisor
                    avg_self = running_self / divisor
                    avg_change = running_change / divisor

                    if writer is not None:
                        writer.add_scalar("train/total_loss", avg_loss, global_step)
                        writer.add_scalar("train/action_loss", avg_act, global_step)
                        writer.add_scalar("train/consist_loss", avg_cons, global_step)
                        writer.add_scalar("train/video_loss", avg_vid, global_step)
                        writer.add_scalar("train/self_loss", avg_self, global_step)
                        writer.add_scalar("train/change_loss", avg_change, global_step)
                        writer.add_scalar("train/lr", lr, global_step)
                        writer.flush()

                    print(
                        f"Step [{global_step:6d}/{args.max_steps}] | "
                        f"Loss: {avg_loss:.4f} | "
                        f"Act: {avg_act:.4f} | "
                        f"Cons: {avg_cons:.4f} | "
                        f"Vid: {avg_vid:.4f} | "
                        f"Self: {avg_self:.4f} | "
                        f"Chg: {avg_change:.4f} | "
                        f"LR: {lr:.2e}",
                        flush=True,
                    )

                    running_loss = 0.0
                    running_act = 0.0
                    running_cons = 0.0
                    running_vid = 0.0
                    running_self = 0.0
                    running_change = 0.0

                if rank == 0 and (global_step % args.save_interval == 0 or global_step == args.max_steps):
                    ckpt_path = Path(args.output_dir) / f"step_{global_step}.pt"
                    torch.save(
                        {
                            "step": global_step,
                            "model_state_dict": raw_model.state_dict(),
                            "ema_model_state_dict": ema.state_dict() if ema is not None else None,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "args": vars(args),
                        },
                        ckpt_path,
                    )
                    print(f"[Rank 0] Saved checkpoint: {ckpt_path} (EMA={ema is not None})", flush=True)

                if global_step >= args.max_steps:
                    break

    if rank == 0:
        final_path = Path(args.output_dir) / "final.pt"
        torch.save(
            {
                "step": global_step,
                "model_state_dict": raw_model.state_dict(),
                "ema_model_state_dict": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            },
            final_path,
        )
        print(f"[Rank 0] Training complete! Final checkpoint saved to {final_path}", flush=True)
        if writer is not None:
            writer.close()

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
