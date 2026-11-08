# Parvulus: A 10M-Scale World Action Model for Robot Manipulation

[![CoRL 2026 Workshop](https://img.shields.io/badge/CoRL%202026-TAG%20Workshop-darkblue.svg)](https://actiongapworkshop.github.io/)
[![OpenReview Paper](https://img.shields.io/badge/OpenReview-Paper-darkred.svg)](https://openreview.net/forum?id=VcS0dE1Aoz)
[![Project Page](https://img.shields.io/badge/Project-Webpage-blue.svg)](https://aasivas.github.io/Parvulus/)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official PyTorch implementation and reproduction codebase for **Parvulus**, a compact 10M-parameter Flow Matching World Action Model (WAM) for dual-perspective continuous robotic manipulation on the LIBERO benchmark suite.

---

## Highlights

- **9.90M parameters** (19.8 MB in BF16) active at inference time, operating at **$>100\text{ Hz}$** ($<10\text{ ms}$ per 8-step action chunk).
- Regularized during training by three auxiliary decoders (video flow $\mathcal{L}_{\text{video}}$, denoising self-reconstruction $\mathcal{L}_{\text{self}}$, and motion change $\mathcal{L}_{\text{change}}$) that detach at test time with **0 FLOP overhead**.
- Up to 8-step open-loop action chunking (`replan_stride=8`) with KV-cached cross-attention.
- Reaches **90.5% overall success** (362/400) on standard LIBERO-40 ($N=400$ trials), training 100% from scratch without pretraining.

---

## 📦 System Requirements & Pinned Environment

> [!IMPORTANT]
> **CRITICAL REPRODUCIBILITY NOTICE**
> All LIBERO benchmarks must be run under **Python 3.10.x, MuJoCo 2.3.7, and NumPy 1.26.4**.
> Upstream MuJoCo 3.0+ rewrote specular shaders and sRGB handling, causing severe visual domain shift that degrades `libero_object` performance from **95% down to 0%**. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for details.

### Quick Setup

```bash
# 1. Clone repository
git clone https://github.com/aasivas/Parvulus.git
cd Parvulus

# 2. Create conda environment
conda env create -f environment.yml
conda activate parvulus

# 3. Ensure LIBERO is cloned/installed (expected at ./LIBERO or ../LIBERO)
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git

# 4. Verify pinned dependencies
python -c "import mujoco, numpy as np; print('MuJoCo:', mujoco.__version__); print('NumPy:', np.__version__)"
# Expected: MuJoCo: 2.3.7, NumPy: 1.26.4
```

---

## 🚀 Quickstart: Python API

```python
import numpy as np
from policy import ParvulusPolicy

# 1. Initialize Parvulus policy (discrete 8-step chunk execution)
policy = ParvulusPolicy.from_pretrained(
    "checkpoints/parvulus/step_80000.pt",
    device="cuda",          # Options: 'cuda', 'cpu', 'xpu', or 'auto'
    replan_stride=8,        # Open-loop chunk stride C=8
    use_kv_cache=True,      # Fast precomputed cross-attention KV caching (<10ms)
)

# 2. Reset policy for a new episode
policy.reset("pick up the black bowl and place it on the plate")

# 3. Closed-loop robot execution loop
# agent_img, wrist_img are [256, 256, 3] uint8 numpy arrays
for step in range(500):
    action = policy.step(agent_img, wrist_img)  # returns [7] float32 action
    # Execute action: [dx, dy, dz, droll, dpitch, dyaw, gripper]
```

### CLI Latency Benchmarking

```bash
# Measure hardware chunk inference latency and control frequency (FPS)
python infer.py --benchmark --checkpoint checkpoints/parvulus/step_80000.pt --num_iters 100
```

---

## Training from Scratch

Parvulus trains from scratch on the official LIBERO demonstration corpus (1,693 demonstrations, 333,347 transitions) using a two-cycle Warmup-Stable-Decay (WSD) schedule.

### 1. Download Dataset

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('physical-intelligence/libero', repo_type='dataset', local_dir='data/libero_hf')"
```

### 2. Stage 1: Warmup-Stable-Decay (0 $\to$ 70,000 Steps)

Trains across 4 GPUs with micro-batch size 8, gradient accumulation 4 (effective batch size 128), and peak learning rate $2 \times 10^{-4}$:

```bash
bash scripts/train_from_scratch.sh
```

### 3. Stage 2: Deep Cyclical Annealing (70,000 $\to$ 105,000 Steps)

Resumes from `step_70000.pt`, micro-warms up to $4 \times 10^{-5}$, and deeply anneals to $2 \times 10^{-6}$ with boosted consistency regularization ($\lambda_{\text{consist}} = 0.8$) and Polyak EMA tracking ($\beta = 0.9995$). Peak performance checkpoint landed at **Step 80,000** (`step_80000.pt`) in 2 out of 3 reproduction runs, but can be anywhere between 70,000 to 105,000:

```bash
bash scripts/train_extended_wsd.sh checkpoints/parvulus_stage1/step_70000.pt
```

Or run Stage 1, Stage 2, and the 400-trial evaluation end-to-end with one command:

```bash
bash scripts/reproduce.sh
```

### 4. Fast Dry-Run Verification (No Dataset Required)

To smoke test the entire multi-task training pipeline, loss heads, and optimizer on synthetic batches:

```bash
python train.py --synthetic_data --max_steps 5 --batch_size 2 --grad_accum_steps 1
```

---

## Benchmark Evaluation & Results

### Evaluating Checkpoints on Canonical LIBERO

```bash
# 1. Fast 120-Trial Multi-Task Validation (40 tasks x 3 seeds)
python evaluate.py \
    --checkpoint checkpoints/parvulus/step_80000.pt \
    --num_trials 3 \
    --num_workers 4

# 2. Full 400-Trial Multi-Seed Benchmark (40 tasks x 10 seeds)
python evaluate.py \
    --checkpoint checkpoints/parvulus/step_80000.pt \
    --num_trials 10 \
    --num_workers 4
```

### Verified Benchmark Targets ($N=400$ Trials, Discrete $C=8$)

| Benchmark Suite | Total Tasks | Trials ($N$) | Success Rate |
| :--- | :---: | :---: | :---: |
| **`libero_spatial`** | 10 | 100 | **93.0%** (93/100) |
| **`libero_object`** | 10 | 100 | **96.0%** (96/100) |
| **`libero_goal`** | 10 | 100 | **93.0%** (93/100) |
| **`libero_10`** (Long-Horizon) | 10 | 100 | **80.0%** (80/100) |
| **OVERALL BENCHMARK** | **40** | **400** | **90.5%** (362/400) |

---

## Repository Structure

```
Parvulus/
├── assets/
│   ├── action_scale.json               # Action normalization bounds [-1, 1]
│   └── projected_embeddings_libero_40.json # Pre-cached 256-dim T5 embeddings
├── docs/                               # Project webpage (GitHub Pages)
├── scripts/
│   ├── reproduce.sh                    # End-to-end Stage 1 + Stage 2 + 400-trial eval
│   ├── train_from_scratch.sh           # Stage 1 training launcher (0 -> 70k steps)
│   ├── train_extended_wsd.sh           # Stage 2 annealing launcher (70k -> 105k steps)
│   ├── evaluate_paper_benchmarks.sh    # Evaluation suite launcher
│   └── verify_reproduction_cpu.sh      # Fast CPU dry-run smoke test
├── src/
│   ├── action_utils.py                 # Normalization and denormalization utilities
│   ├── augment.py                      # Structured physical corruptions
│   ├── dataset.py                      # LiberoDualViewChunkDataset & data collator
│   ├── text_encoder.py                 # Frozen T5-small encoder + projection head
│   ├── t5_utils.py                     # Base64 embedding serialization / loading
│   └── models/
│       ├── __init__.py
│       └── parvulus.py                 # ParvulusFlowModel & OptimizedKVCacheModel
├── evaluate.py                         # Unified benchmark evaluation entrypoint
├── infer.py                            # Standalone CLI inference & benchmarking
├── policy.py                           # Clean high-level Python robot control API
├── train.py                            # Unified training entrypoint
├── environment.yml                     # Pinned Conda environment
├── requirements.txt                    # Pinned pip requirements
├── REPRODUCIBILITY.md                   # Environment & lighting regression guide
└── README.md                           # Main documentation
```

---

## Citation

```bibtex
@inproceedings{sivas2026parvulus,
  title={Parvulus: A 10M-Scale World Action Model for Robot Manipulation},
  author={Sivas, Abdullah Ali and Lam, Peter Cho-Ho and Zhou, Zirui and Zhang, Yong},
  booktitle={CoRL 2026 Workshop on The Action Gap: Large Generative Models Learn Rich Knowledge},
  year={2026},
  url={https://openreview.net/forum?id=VcS0dE1Aoz}
}
```
