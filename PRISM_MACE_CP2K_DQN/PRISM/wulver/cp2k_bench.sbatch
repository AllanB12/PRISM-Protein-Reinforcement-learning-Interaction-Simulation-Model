#!/bin/bash -l
#SBATCH --job-name=prism-cp2kbench
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Times CP2K on real SPICE molecules of three sizes under a few cutoff / vacuum settings, and
# measures how much the forces change versus the reference setting. Sizes the DFT budget.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/cp2k_bench.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh cp2k
python -u wulver/cp2k_bench.py
