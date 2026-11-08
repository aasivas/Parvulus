#!/usr/bin/env python3
"""CLI Inference & Latency Benchmarking Entrypoint for Parvulus (discrete, replan_stride=8)."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from policy import ParvulusPolicy


def load_image_or_synthetic(image_path: str = None, resolution: int = 256) -> np.ndarray:
    if image_path and Path(image_path).exists():
        img = Image.open(image_path).convert("RGB").resize((resolution, resolution))
        return np.array(img, dtype=np.uint8)
    return np.random.randint(0, 256, (resolution, resolution, 3), dtype=np.uint8)


def parse_args():
    parser = argparse.ArgumentParser(description="Parvulus CLI Inference & Latency Benchmark")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/parvulus/step_80000.pt", help="Path to checkpoint (.pt)")
    parser.add_argument("--instruction", type=str, default="pick up the black bowl and place it on the plate", help="Task instruction")
    parser.add_argument("--image_agent", type=str, default=None, help="Agentview image path (optional)")
    parser.add_argument("--image_wrist", type=str, default=None, help="Wristview image path (optional)")
    parser.add_argument("--device", type=str, default="auto", help="Device ('cuda', 'xpu', 'cpu', or 'auto')")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark loop")
    parser.add_argument("--num_iters", type=int, default=50, help="Number of benchmark iterations")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("  PARVULUS WORLD ACTION MODEL - CLI INFERENCE & BENCHMARK")
    print(f"  - Checkpoint: {args.checkpoint}")
    print(f"  - Mode: discrete (Stride C=8)")
    print(f"  - Instruction: '{args.instruction}'")
    print("=" * 70)

    policy = ParvulusPolicy(
        checkpoint_path=args.checkpoint or None,
        device=args.device,
        replan_stride=8,
    )

    agent_img = load_image_or_synthetic(args.image_agent)
    wrist_img = load_image_or_synthetic(args.image_wrist)

    if args.benchmark:
        print(f"\nRunning {args.num_iters} benchmark iterations on {policy.device}...")
        policy.reset(args.instruction)

        for _ in range(5):
            _ = policy.predict_chunk(agent_img, wrist_img)

        if policy.device.type == "cuda":
            torch.cuda.synchronize()

        latencies = []
        for _ in range(args.num_iters):
            t0 = time.perf_counter()
            _ = policy.predict_chunk(agent_img, wrist_img)
            if policy.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        latencies = np.array(latencies)
        mean_lat = np.mean(latencies)
        p50 = np.median(latencies)
        p95 = np.percentile(latencies, 95)
        fps = 1000.0 / mean_lat * 8.0

        print(f"Latency Benchmark Results ({args.num_iters} iterations):")
        print(f"  - Mean Latency per 8-step Chunk: {mean_lat:.2f} ms")
        print(f"  - Median (p50): {p50:.2f} ms | 95th Percentile (p95): {p95:.2f} ms")
        print(f"  - Control Action Frequency: {fps:.1f} Hz (Effective Robot Control Rate)")
        return

    policy.reset(args.instruction)
    t0 = time.perf_counter()
    chunk = policy.predict_chunk(agent_img, wrist_img)
    t1 = time.perf_counter()

    print(f"\nPredicted 8-Step Action Chunk (Elapsed: {(t1 - t0)*1000:.2f} ms):")
    print(f"Shape: {chunk.shape} [H=8 steps, 7-DoF actions]")
    print(f"Actions:\n{np.array2string(chunk, precision=4, suppress_small=True)}")


if __name__ == "__main__":
    main()
