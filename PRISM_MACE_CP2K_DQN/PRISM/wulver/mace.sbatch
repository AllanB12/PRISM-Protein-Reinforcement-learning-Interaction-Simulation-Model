#!/bin/bash -l
#SBATCH --job-name=prism-mace
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=72:00:00
# Trains the cheap MACE force field for one family on an A100 slice, then benchmarks it on the
# held-out test molecules. A resubmit continues from MACE's latest checkpoint.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/mace.sbatch spice   (or mdcath)
# Out of GPU memory (likely for 1,000+ atom proteins)? Ask for a bigger slice if the course allows:
#   sbatch --gres=gpu:a100_20g:1 wulver/mace.sbatch mdcath
set -euo pipefail
FAMILY=${1:?Pass the family: spice or mdcath}
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh

run() { python -u prism.py --config config.wulver.json "$@" --family "$FAMILY"; }
run inspect
run prepare
run train-mace
run benchmark-mace
