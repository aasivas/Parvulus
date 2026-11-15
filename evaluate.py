#!/usr/bin/env python3
"""Unified Benchmark Evaluator for Parvulus World Action Model on LIBERO.

Evaluates discrete 8-step open-loop action chunks (replan_stride=8) with
multi-process worker sharding across GPUs or CPU cores, and validates the
runtime environment against the MuJoCo 3.x lighting regression.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
# Upstream LIBERO calls torch.load(init_states_path) without weights_only=False,
# which fails under PyTorch >= 2.6 (weights_only=True default) for pickled NumPy arrays.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

for cand in [PACKAGE_DIR / "LIBERO", PACKAGE_DIR.parent / "LIBERO"]:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from policy import ParvulusPolicy

try:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
except ModuleNotFoundError:
    try:
        from libero import benchmark, get_libero_path
        from libero.envs import OffScreenRenderEnv
    except ModuleNotFoundError:
        benchmark = None
        get_libero_path = None
        OffScreenRenderEnv = None

TASK_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
MAX_STEPS = {
    "libero_spatial": 500,
    "libero_object": 500,
    "libero_goal": 500,
    "libero_10": 600,
}


def validate_environment(strict: bool = True):
    """Guards against upstream MuJoCo 3.x lighting shifts and NumPy 2.x ABI breaks."""
    errors = []

    if sys.version_info >= (3, 11):
        errors.append(
            f"Python {sys.version.split()[0]} detected. LIBERO requires Python 3.10.x "
            "because prebuilt MuJoCo 2.3.7 wheels are only available for Python <= 3.10."
        )

    try:
        import mujoco
        if not mujoco.__version__.startswith("2.3."):
            errors.append(
                f"MuJoCo {mujoco.__version__} detected. LIBERO models were trained on MuJoCo 2.3.7. "
                "MuJoCo 3.0+ rewrote specular shaders and sRGB handling, dropping success to 0% on object manipulation."
            )
    except ImportError:
        errors.append("MuJoCo is not installed. Install via `pip install mujoco==2.3.7` in Python 3.10.")

    if int(np.__version__.split(".")[0]) >= 2:
        errors.append(
            f"NumPy {np.__version__} detected. Robosuite and MuJoCo 2.3.7 require NumPy 1.26.4 (`numpy<2.0.0`)."
        )

    if errors:
        msg = "\n".join([f"  [!] {e}" for e in errors])
        header = (
            "\n" + "=" * 75 + "\n"
            "  CRITICAL ENVIRONMENT VALIDATION WARNING\n"
            + "=" * 75 + "\n"
            + msg + "\n"
            + "-" * 75 + "\n"
            "  Refer to REPRODUCIBILITY.md for setup instructions.\n"
            + "=" * 75 + "\n"
        )
        if strict:
            raise RuntimeError(header)
        print(header, file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Parvulus World Action Model on LIBERO")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/parvulus/step_80000.pt", help="Path to checkpoint")
    parser.add_argument("--suites", type=str, default="all", help="Suites: 'all' or comma-separated names")
    parser.add_argument("--task_id", type=int, default=None, help="Optional single task ID to evaluate per suite")
    parser.add_argument("--num_trials", type=int, default=3, help="Trials per task (3 -> 120 trials, 10 -> 400 trials)")
    parser.add_argument("--num_workers", type=int, default=4, help="Parallel worker processes / GPUs")
    parser.add_argument("--worker_id", type=int, default=None, help="Internal worker index for sharding")
    parser.add_argument("--device", type=str, default=None, help="Device ('cpu', 'cuda', 'cuda:0', etc.)")
    parser.add_argument("--output_dir", type=str, default="outputs/evaluation", help="Directory to save evaluation results")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation random seed")
    parser.add_argument("--allow_env_mismatch", action="store_true", default=False, help="Warn instead of failing on environment mismatch")
    return parser.parse_args()


def run_worker_shard(args):
    """Runs a single worker shard evaluating a subset of tasks."""
    validate_environment(strict=not args.allow_env_mismatch)

    if OffScreenRenderEnv is None:
        raise RuntimeError("LIBERO benchmark suite is not installed or importable.")

    device_str = args.device
    if device_str is None:
        if torch.cuda.is_available():
            device_str = f"cuda:{args.worker_id}" if args.worker_id is not None else "cuda:0"
        else:
            device_str = "cpu"

    if device_str == "cpu":
        threads_per_worker = max(1, (os.cpu_count() or 8) // max(1, args.num_workers))
        torch.set_num_threads(threads_per_worker)

    policy = ParvulusPolicy(
        checkpoint_path=args.checkpoint,
        device=device_str,
        replan_stride=8,
    )

    if args.suites == "all":
        selected_suites = TASK_SUITES
    else:
        selected_suites = [s.strip() for s in args.suites.split(",")]

    all_tasks = []
    bm = benchmark.get_benchmark_dict()
    for suite_name in selected_suites:
        suite = bm[suite_name]()
        task_ids = [args.task_id] if args.task_id is not None else range(suite.get_num_tasks())
        for task_id in task_ids:
            task = suite.get_task(task_id)
            all_tasks.append((suite_name, task_id, task.language))

    worker_id = args.worker_id if args.worker_id is not None else 0
    assigned_tasks = [all_tasks[i] for i in range(len(all_tasks)) if i % args.num_workers == worker_id]

    shard_results = []
    print(f"[Worker {worker_id}] Assigned {len(assigned_tasks)} tasks across {selected_suites} on {device_str}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_file = out_dir / f"eval_shard_{worker_id}.json"

    for suite_name, task_id, task_desc in assigned_tasks:
        suite = bm[suite_name]()
        task = suite.get_task(task_id)
        task_name = task.name

        init_states = suite.get_task_init_states(task_id)
        max_steps = MAX_STEPS.get(suite_name, 500)

        task_successes = 0
        task_trials = 0

        for trial_idx in range(args.num_trials):
            state_idx = trial_idx % len(init_states)
            init_state = init_states[state_idx]

            bddl_file_path = os.path.join(
                get_libero_path("bddl_files"),
                task.problem_folder,
                task.bddl_file,
            )
            env_args = {
                "bddl_file_name": bddl_file_path,
                "camera_heights": 256,
                "camera_widths": 256,
            }
            env = OffScreenRenderEnv(**env_args)
            env.seed(args.seed + trial_idx * 1000 + task_id)
            env.reset()
            obs = env.set_init_state(init_state)

            # Initial settling with open gripper
            settle_noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            for _ in range(5):
                obs, _, _, _ = env.step(settle_noop)

            policy.reset(task_desc)
            success = False

            for step in range(max_steps):
                agent_img = obs["agentview_image"]
                wrist_img = obs["robot0_eye_in_hand_image"]

                action = policy.step(agent_img, wrist_img)
                obs, reward, done, info = env.step(action)

                if done:
                    success = True
                    break

            env.close()

            task_trials += 1
            if success:
                task_successes += 1

            status_sym = "[OK]" if success else "[X]"
            print(f"[Worker {worker_id}] {status_sym} {suite_name} | Task {task_id:02d} | Trial {trial_idx+1}/{args.num_trials} -> {task_desc[:55]}", flush=True)

        shard_results.append({
            "suite": suite_name,
            "task_id": task_id,
            "task_name": task_name,
            "task_description": task_desc,
            "successes": task_successes,
            "trials": task_trials,
            "success_rate": task_successes / max(1, task_trials),
        })

        with open(shard_file, "w") as f:
            json.dump(shard_results, f, indent=2)

    print(f"[Worker {worker_id}] Evaluation complete! Results saved to {shard_file}")


def main():
    args = parse_args()
    validate_environment(strict=not args.allow_env_mismatch)

    if args.worker_id is not None:
        run_worker_shard(args)
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = args.num_workers

    print("=" * 75)
    print(f"  LAUNCHING PARVULUS BENCHMARK EVALUATOR")
    print(f"  - Checkpoint: {args.checkpoint}")
    print(f"  - Mode: discrete (Stride C=8)")
    print(f"  - Suites: {args.suites}")
    print(f"  - Trials per task: {args.num_trials}")
    print(f"  - Device: {target_device} | Workers: {num_workers}")
    print("=" * 75)

    start_time = time.time()
    processes = []

    for w_id in range(num_workers):
        log_file = out_dir / f"worker_{w_id}.log"
        cmd = [
            sys.executable,
            __file__,
            "--checkpoint", args.checkpoint,
            "--suites", args.suites,
            "--num_trials", str(args.num_trials),
            "--num_workers", str(num_workers),
            "--worker_id", str(w_id),
            "--seed", str(args.seed),
            "--output_dir", str(out_dir),
        ]
        if args.task_id is not None:
            cmd.extend(["--task_id", str(args.task_id)])
        if args.device:
            cmd.extend(["--device", args.device])
        if args.allow_env_mismatch:
            cmd.append("--allow_env_mismatch")

        with open(log_file, "w") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            processes.append((w_id, log_file, p))

    failed_workers = []
    for w_id, log_file, p in processes:
        p.wait()
        if p.returncode != 0:
            failed_workers.append((w_id, p.returncode, log_file))

    if failed_workers:
        details = "; ".join(
            f"worker {w_id} exited with code {rc} (see {log_file})"
            for w_id, rc, log_file in failed_workers
        )
        raise RuntimeError(f"Evaluation failed: {details}")

    all_results = []
    for w_id in range(num_workers):
        shard_path = out_dir / f"eval_shard_{w_id}.json"
        if shard_path.exists():
            with open(shard_path) as f:
                all_results.extend(json.load(f))

    elapsed = time.time() - start_time

    suite_stats = {}
    total_successes = 0
    total_trials = 0

    for item in all_results:
        s = item["suite"]
        if s not in suite_stats:
            suite_stats[s] = {"successes": 0, "trials": 0}
        suite_stats[s]["successes"] += item["successes"]
        suite_stats[s]["trials"] += item["trials"]
        total_successes += item["successes"]
        total_trials += item["trials"]

    summary = {
        "checkpoint": args.checkpoint,
        "mode": "discrete",
        "replan_stride": 8,
        "total_trials": total_trials,
        "total_successes": total_successes,
        "overall_success_rate": total_successes / max(1, total_trials),
        "suite_metrics": {
            s: {
                "successes": st["successes"],
                "trials": st["trials"],
                "success_rate": st["successes"] / max(1, st["trials"]),
            }
            for s, st in suite_stats.items()
        },
        "elapsed_seconds": elapsed,
        "task_results": all_results,
    }

    summary_file = out_dir / "benchmark_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print(f"  EVALUATION SUMMARY ({elapsed/60:.2f} min elapsed):")
    print(f"  - Total Trials: {total_trials} | Total Successes: {total_successes}")
    print(f"  - OVERALL SUCCESS RATE: {100.0 * total_successes / max(1, total_trials):.1f}%")
    for s, st in suite_stats.items():
        sr = 100.0 * st["successes"] / max(1, st["trials"])
        print(f"    * {s:<18}: {sr:5.1f}% ({st['successes']}/{st['trials']})")
    print("=" * 75)


if __name__ == "__main__":
    main()
