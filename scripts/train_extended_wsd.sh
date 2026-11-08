#!/usr/bin/env bash
# ==============================================================================
# Parvulus: Stage 2 Extended Cyclical Annealing (70,000 -> 105,000 Steps)
# Resumes from Stage 1 (step_70000.pt), micro-warms up to 4e-5, and deeply
# anneals to 2e-6 with increased consistency regularization (lambda_consist=0.8).
# Peak performance checkpoint lands at Step 80,000 (step_80000.pt).
# ==============================================================================
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F',' '{print NF}')
STAGE1_CKPT="${1:-checkpoints/parvulus_stage1/step_70000.pt}"
OUTPUT_DIR="${2:-checkpoints/parvulus_stage2}"
LOG_DIR="${3:-runs/parvulus_stage2}"
DATA_DIR="${4:-data/libero_hf}"

if [ ! -f "${STAGE1_CKPT}" ]; then
    echo "ERROR: Stage 1 checkpoint not found at: ${STAGE1_CKPT}"
    echo "Please provide the path to step_70000.pt as first argument."
    exit 1
fi

echo "================================================================="
echo "  Launching Parvulus Stage 2 Deep Cyclical Annealing"
echo "  - Resuming from: ${STAGE1_CKPT}"
echo "  - Schedule: 70k -> 105k (Warmup to 4e-5, Deep Cosine to 2e-6)"
echo "  - Regularization: lambda_consist = 0.8"
echo "  - GPUs: ${NUM_GPUS} (${CUDA_VISIBLE_DEVICES})"
echo "================================================================="

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

torchrun --nproc_per_node="${NUM_GPUS}" --master_port=29588 train.py \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --batch_size 8 \
    --grad_accum_steps 4 \
    --lr 4e-5 \
    --min_lr 2e-6 \
    --warmup_from_lr 1e-5 \
    --start_step 70000 \
    --max_steps 105000 \
    --warmup_steps 1000 \
    --decay_steps 34000 \
    --save_interval 5000 \
    --log_interval 50 \
    --weight_decay 1e-4 \
    --grad_clip 1.0 \
    --lambda_consist 0.8 \
    --lambda_video 0.3 \
    --lambda_self 0.1 \
    --lambda_change 0.1 \
    --use_ema \
    --ema_decay 0.9995 \
    --num_workers 4 \
    --seed 42 \
    --resume "${STAGE1_CKPT}"
