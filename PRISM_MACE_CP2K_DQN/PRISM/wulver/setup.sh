#!/bin/bash -l
# One-time setup. Run on a GPU compute node, not the login node:
#   srun -p course_gpu --qos=course --gres=gpu:a100_10g:1 -c 4 --mem=16G -t 1:00:00 --pty bash
#   cd /course/2026/fall/ds/492/mx6/$LOGNAME/PRISM/PRISM_MACE_CP2K_DQN/PRISM && bash wulver/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PRISM_NO_ACTIVATE=1 source wulver/env.sh
mkdir -p "$PRISM_DATA" "$PRISM_RAW" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"

# conda, not mamba: the mamba launcher in Wulver's Miniforge3/24.11.3-0 module is broken
# ("No module named 'mamba'"); this conda already uses the libmamba solver.
if [ ! -x "$PRISM_ENV/bin/python" ]; then
    rm -rf "$PRISM_ENV"          # a half-made env from an interrupted run
    conda create -y -p "$PRISM_ENV" python=3.10
fi
set +u; conda activate "$PRISM_ENV"; set -u
# Versions from the DS-492 quick-start. MACE and ASE come from pip so they reuse this exact torch
# (a conda install could pull in a second, CPU-only torch).
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt h5py huggingface_hub

echo "--- checks"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
python -c "import mace, ase, scipy, h5py; print('mace', mace.__version__, 'ase', ase.__version__)"
command -v mace_run_train

# The CP2K test uses one core here; rl.sbatch gives CP2K one MPI rank per task.
source wulver/env.sh cp2k
python wulver/check_cp2k.py
# Free the install caches: the course quota is 100 GB per student.
rm -rf "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
du -sh "$PRISM_ENV"
echo "Setup OK. Next: sbatch wulver/build_data.sbatch"
