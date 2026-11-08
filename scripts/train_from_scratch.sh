#!/usr/bin/env bash
# ==============================================================================
# Parvulus: Stage 1 Training from Scratch (0 -> 70,000 Steps)
# Architecture:
#   - Dual-View 256x256 Image Backbone + Intermediate CVMixer Cross-View Fusion
#   - 4-Layer Continuous Action Chunk Flow Matching Decoder (H=8, C=4)
#   - Auxiliary Decoders (Video, Denoising Self-Reconstruction, Motion Change)
#   - Warmup-Stable-Decay (WSD) Schedule (2k warmup, plateau to 50k, decay to 70k)
#   - Micro-batch: 8 | Grad Accum: 4 | 4 GPUs -> Effective Total Batch Size: 128
# ==============================================================================
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F',' '{print NF}')
OUTPUT_DIR="${1:-checkpoints/parvulus_stage1}"
LOG_DIR="${2:-runs/parvulus_stage1}"
DATA_DIR="${3:-data/libero_hf}"

echo "================================================================="
echo "  Launching Parvulus Stage 1 Training from Scratch"
echo "  - GPUs: ${NUM_GPUS} (${CUDA_VISIBLE_DEVICES})"
echo "  - Dataset: ${DATA_DIR}"
echo "  - Checkpoints: ${OUTPUT_DIR}"
echo "  - Logs: ${LOG_DIR}"
echo "================================================================="

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

torchrun --nproc_per_node="${NUM_GPUS}" --master_port=29577 train.py \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --batch_size 8 \
    --grad_accum_steps 4 \
    --lr 2e-4 \
    --min_lr 1e-5 \
    --weight_decay 1e-4 \
    --max_steps 70000 \
    --warmup_steps 2000 \
    --decay_steps 20000 \
    --save_interval 5000 \
    --log_interval 50 \
    --grad_clip 1.0 \
    --lambda_consist 0.5 \
    --lambda_video 0.5 \
    --lambda_self 0.1 \
    --lambda_change 0.1 \
    --use_ema \
    --ema_decay 0.9995 \
    --num_workers 4 \
    --seed 42
