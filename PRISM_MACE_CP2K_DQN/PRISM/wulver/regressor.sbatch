#!/bin/bash -l
#SBATCH --job-name=prism-regressor
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Supervised baseline: trains a network to predict the cheap model's per-step force error from
# the DQN's own observation (same data, no new DFT), then re-runs the replay so every agent is
# also compared with this predictor at the same DFT budget. Runs on CPU.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/regressor.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh
python -u prism.py --config "$PRISM_CONFIG" train-regressor --family spice
python -u prism.py --config "$PRISM_CONFIG" replay-eval --family spice
