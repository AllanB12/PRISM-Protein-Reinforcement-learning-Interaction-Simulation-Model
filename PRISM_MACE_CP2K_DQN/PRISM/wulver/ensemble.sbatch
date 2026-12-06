#!/bin/bash -l
#SBATCH --job-name=prism-ens
#SBATCH --output=%x.%A_%a.out
#SBATCH --error=%x.%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=12:00:00
#SBATCH --array=0-2
# Trains one MACE ensemble member per array task (seed = config seed + task id), then
# benchmarks it on held-out molecules. The spread between members is the uncertainty signal
# used by the on-the-fly (FLARE-style) baseline and fed to the RL agent.
# Needs prepared data: sbatch wulver/prepare.sbatch spice   (then --dependency=afterok:<id>)
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/ensemble.sbatch spice
set -euo pipefail
FAMILY=${1:-spice}
K=${SLURM_ARRAY_TASK_ID:?Submit with sbatch so the array sets SLURM_ARRAY_TASK_ID}
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh

run() { python -u prism.py --config config.wulver.json "$@" --family "$FAMILY" --member "$K"; }
run train-mace
run benchmark-mace
