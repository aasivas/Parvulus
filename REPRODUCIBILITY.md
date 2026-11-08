# Parvulus Reproducibility & Environment Guide

> [!IMPORTANT]
> **CRITICAL REPRODUCIBILITY NOTICE**
> All LIBERO benchmarks and checkpoints in this repository **must be evaluated using Python 3.10.x, MuJoCo 2.3.7, and NumPy 1.26.4.**
> Evaluating under **MuJoCo 3.0+** or with **NumPy 2.x** triggers an upstream rendering distribution shift that degrades `libero_object` success from **95% down to 0%**.

---

## 1. The MuJoCo 3.x Lighting Regression

On a fresh Linux install (e.g. Ubuntu 24.04 LTS which ships with Python 3.12), running `pip install mujoco`, PyPI automatically installs `mujoco>=3.0.0`. This triggers catastrophic failure:

### A. Specular Pipeline Rewrite
- **MuJoCo 2.3.7**: Uses classic unnormalized Phong shading. Specular reflections from ambient light disperse broadly across the floor and walls.
- **MuJoCo 3.0+**: Migrated to energy-conserving normalized Blinn-Phong shading, multiplying specular highlights by:
  $$\frac{\text{shininess} + 2}{2\pi}$$
- In `libero_object`, the living room walls and floor are defined with low shininess ($\text{shininess} = 0.1$). This multiplier cuts specular reflection intensity down by **$\approx 66.6\%$** ($\frac{2.1}{2\pi} \approx 0.334$). Wall luminance collapses from $Y \approx 165$ down to $Y \approx 113$.
- **Failure Mode**: The visual encoder was trained on MuJoCo 2.3.7. To the model, the darkened wall resembles the occluded shadow of the deposit basket. At step 0, the policy closes its gripper on empty air (**"phantom grasp"**) and immediately flies to the basket, completely ignoring the object (**0% success across all 10 tasks**).

### B. Automatic sRGB Decompression
- MuJoCo 3.0+ introduced automatic sRGB gamma decompression ($I^{2.2}$) for textures containing sRGB chunks, corrupting the dynamic range and packaging colors of grocery objects (`alphabet_soup`, `cream_cheese`, `butter`).

---

## 2. System Prerequisites

| Package | Required Version | Rationale |
| :--- | :--- | :--- |
| **Python** | `3.10.x` | Prebuilt `mujoco==2.3.7` wheels on PyPI only exist for Python $\le 3.10$. |
| **MuJoCo** | `2.3.7` | Matches the official LIBERO training environment and OpenGL shading pipeline. |
| **NumPy** | `1.26.4` (`<2.0.0`) | MuJoCo 2.3.7 and Robosuite 1.4.1 C-ABI requires NumPy 1.x. |
| **Robosuite** | `1.4.1` | Simulation framework for LIBERO manipulation environments. |
| **PyTorch** | `>=2.0.0` | Compatible with CUDA, XPU, and CPU execution. |

---

## 3. Verified Installation

### Option A: Conda (Recommended)

```bash
# 1. Clone repository
git clone https://github.com/aasivas/Parvulus.git
cd Parvulus

# 2. Create environment from verified environment.yml
conda env create -f environment.yml
conda activate parvulus

# 3. Ensure LIBERO is cloned (expected at ./LIBERO or ../LIBERO)
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git

# 4. Verify environment
python -c "import mujoco, numpy as np; print('MuJoCo:', mujoco.__version__); print('NumPy:', np.__version__)"
# Expected:
# MuJoCo: 2.3.7
# NumPy: 1.26.4
```

### Option B: Python Virtual Environment (`uv` / `venv`)

```bash
# 1. Ensure Python 3.10 is installed (via uv or system package manager)
uv python install 3.10.14
uv venv venv310 --python 3.10.14
source venv310/bin/activate

# 2. Install pinned core dependencies
pip install --upgrade pip
pip install "numpy==1.26.4" "mujoco==2.3.7" "robosuite==1.4.1" "gym==0.21.0" "bddl==1.0.1"

# 3. Install PyTorch & ML dependencies
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu124  # or cpu
pip install transformers diffusers huggingface_hub opencv-python-headless matplotlib termcolor trimesh pyarrow pillow

# 4. Ensure LIBERO is cloned (expected at ./LIBERO or ../LIBERO)
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
```

---

## 4. Benchmark Reproduction Commands

Evaluations can be run on **either GPU or CPU**. The codebase includes multi-process sharding across 4 workers, defaults `MUJOCO_GL=egl`, and enforces Python 3.10 / MuJoCo 2.3.7 / NumPy 1.26.4 by default (pass `--allow_env_mismatch` only to override):

### Full 400-Trial Benchmark (4 Suites x 10 Tasks x 10 Seeds)

```bash
# On GPU (e.g. 4 GPUs or 1 GPU with 4 workers)
python evaluate.py \
  --checkpoint checkpoints/parvulus/step_80000.pt \
  --output_dir outputs/eval_400_benchmark \
  --num_trials 10 \
  --num_workers 4

# On CPU (4 parallel CPU workers)
python evaluate.py \
  --checkpoint checkpoints/parvulus/step_80000.pt \
  --output_dir outputs/eval_400_benchmark_cpu \
  --num_trials 10 \
  --num_workers 4 \
  --device cpu
```

### Fast 120-Trial Benchmark (4 Suites x 10 Tasks x 3 Seeds)

```bash
python evaluate.py \
  --checkpoint checkpoints/parvulus/step_80000.pt \
  --output_dir outputs/eval_120_benchmark \
  --num_trials 3 \
  --num_workers 4
```

---

## 5. Verified Benchmark Targets

The table below documents verified performance with discrete chunk execution (`C=8`) under native MuJoCo 2.3.7:

| Suite | Trials ($N$) | Discrete ($C=8$) |
| :--- | :---: | :---: |
| **`libero_spatial`** | 100 | **93.0%** (93/100) |
| **`libero_object`** | 100 | **96.0%** (96/100) |
| **`libero_goal`** | 100 | **93.0%** (93/100) |
| **`libero_10`** (Long-Horizon) | 100 | **80.0%** (80/100) |
| **OVERALL** | **400** | **90.5%** (362/400) |

---

## 6. Troubleshooting FAQ

### Q1: Why am I getting 0% on `libero_object`?
**A**: You are running MuJoCo 3.x. Check `python -c "import mujoco; print(mujoco.__version__)"`. If it outputs `3.x.x`, the policy is experiencing severe specular domain shift. Downgrade to `mujoco==2.3.7` in Python 3.10.

### Q2: Why does `pip install mujoco==2.3.7` fail with "No matching distribution found"?
**A**: You are running Python 3.11, 3.12, or 3.13. DeepMind only published prebuilt binary wheels for MuJoCo 2.3.7 for Python $\le 3.10$. Create a Python 3.10 environment (`conda create -n parvulus python=3.10`).

### Q3: Why does Python crash with `ValueError: numpy.dtype size changed`?
**A**: You have NumPy 2.x installed. Downgrade to `numpy==1.26.4`.
