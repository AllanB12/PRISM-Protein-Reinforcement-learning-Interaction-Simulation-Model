#!/bin/bash -l
#SBATCH --job-name=prism-rl
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=24:00:00
# RL loop on SPICE: collect CP2K-audited transitions, train the DQN, evaluate it against the
# baselines, export for the LLM. MACE runs on the GPU slice; CP2K runs on the 8 CPU cores.
# Needs outputs/spice/mace.model from mace.sbatch. Proteins (mdCATH) exceed CP2K's 80-atom limit.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:
#   sbatch --dependency=afterok:<mace job id> wulver/rl.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh cp2k

run() { python -u prism.py --config config.wulver.json "$@"; }
run collect --family spice
run train-dqn --family spice
run evaluate --family spice
run export
