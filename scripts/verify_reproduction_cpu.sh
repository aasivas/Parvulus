#!/usr/bin/env bash
# ==============================================================================
# Parvulus: Fast Local Verification & Smoke Test
# Tests training loop from scratch (synthetic) and model forward inference on CPU.
# ==============================================================================
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

echo "================================================================="
echo "  Step 1: Smoke-testing Training from Scratch (Synthetic Data)"
echo "================================================================="
python train.py \
    --synthetic_data \
    --max_steps 5 \
    --batch_size 2 \
    --grad_accum_steps 1 \
    --log_interval 1 \
    --save_interval 5 \
    --output_dir /tmp/parvulus_verify_ckpt \
    --log_dir /tmp/parvulus_verify_log

echo ""
echo "================================================================="
echo "  Step 2: Testing CLI Inference & Policy Execution"
echo "================================================================="
python infer.py \
    --checkpoint /tmp/parvulus_verify_ckpt/final.pt \
    --instruction "pick up the black bowl and place it on the plate"

echo ""
echo "================================================================="
echo "  [SUCCESS] All Parvulus core pipelines verified end-to-end!"
echo "================================================================="
