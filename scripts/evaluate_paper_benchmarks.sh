#!/usr/bin/env bash
# ==============================================================================
# Parvulus: Benchmark Evaluation Suite (Reproducing Paper Tables 1, 2, and 3)
# ==============================================================================
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/LIBERO:${PYTHONPATH}"
export MUJOCO_GL="egl"

CHECKPOINT="${1:-checkpoints/parvulus/step_80000.pt}"
NUM_TRIALS="${2:-10}"       # 3 for 120 trials, 10 for 400 trials, 50 for 2000 trials
NUM_WORKERS="${3:-4}"
DEVICE="${4:-cuda}"

OUTPUT_DIR="outputs/eval_discrete_c8_trials${NUM_TRIALS}"

echo "================================================================="
echo "  Evaluating Parvulus Benchmark Performance"
echo "  - Checkpoint: ${CHECKPOINT}"
echo "  - Mode: discrete (Stride C=8)"
echo "  - Trials per Task: ${NUM_TRIALS} (Total: $((NUM_TRIALS * 40)))"
echo "  - Parallel Workers: ${NUM_WORKERS} (${DEVICE})"
echo "  - Output Dir: ${OUTPUT_DIR}"
echo "================================================================="

python evaluate.py \
    --checkpoint "${CHECKPOINT}" \
    --suites all \
    --num_trials "${NUM_TRIALS}" \
    --num_workers "${NUM_WORKERS}" \
    --device "${DEVICE}" \
    --output_dir "${OUTPUT_DIR}"
