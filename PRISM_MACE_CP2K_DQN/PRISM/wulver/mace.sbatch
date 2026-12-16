#!/bin/bash -l
#SBATCH --job-name=prism-mace
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=72:00:00
# Trains the cheap MACE force field for one family on an A100 slice, then benchmarks it on the
# held-out test molecules. A resubmit continues from MACE's latest checkpoint.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/mace.sbatch spice   (or mdcath)
# Proteins (up to data.max_atoms_for_mace atoms) use mace_training.batch_size_mdcath and
# hidden_irreps_mdcath to fit the 10 GB slice. Still out of memory? Ask for a bigger slice:
#   sbatch --gres=gpu:a100_20g:1 wulver/mace.sbatch mdcath
set -euo pipefail
FAMILY=${1:?Pass the family: spice or mdcath}
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh

run() { python -u prism.py --config "$PRISM_CONFIG" "$@" --family "$FAMILY"; }
run inspect
run prepare
run train-mace
run benchmark-mace
