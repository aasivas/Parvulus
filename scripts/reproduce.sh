#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${1:-data/libero_hf}"
STAGE1_DIR="${2:-checkpoints/parvulus_stage1}"
STAGE2_DIR="${3:-checkpoints/parvulus_stage2}"

if [ ! -f "${STAGE1_DIR}/step_70000.pt" ]; then
    bash "${SCRIPT_DIR}/train_from_scratch.sh" "${STAGE1_DIR}" "runs/parvulus_stage1" "${DATA_DIR}"
fi

if [ ! -f "${STAGE2_DIR}/step_80000.pt" ]; then
    bash "${SCRIPT_DIR}/train_extended_wsd.sh" "${STAGE1_DIR}/step_70000.pt" "${STAGE2_DIR}" "runs/parvulus_stage2" "${DATA_DIR}"
fi

bash "${SCRIPT_DIR}/evaluate_paper_benchmarks.sh" "${STAGE2_DIR}/step_80000.pt" 10
