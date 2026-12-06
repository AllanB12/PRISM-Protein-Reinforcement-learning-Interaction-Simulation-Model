#!/bin/bash -l
#SBATCH --job-name=prism-prep
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Writes the MACE training files (outputs/<family>/prepared) on a CPU node; no GPU needed.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/prepare.sbatch spice
set -euo pipefail
FAMILY=${1:?Pass the family: spice or mdcath}
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh
python -u prism.py --config config.wulver.json prepare --family "$FAMILY"
