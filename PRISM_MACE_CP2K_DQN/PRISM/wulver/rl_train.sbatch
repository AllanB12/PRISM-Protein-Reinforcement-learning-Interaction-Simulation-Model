#!/bin/bash -l
#SBATCH --job-name=prism-rltrain
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
# Trains one DQN per reward cost weight from the collected transitions (rewards recomputed from
# the stored ingredients, so no new DFT), then replays every decision rule on the held-out,
# fully audited test trajectories: outputs/spice/replay_eval.json. Runs on CPU.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/rl_train.sbatch
#   other weights: sbatch --export=ALL,PRISM_COST_WEIGHTS="0.01 0.1 1" wulver/rl_train.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh
for w in ${PRISM_COST_WEIGHTS:-0.003 0.01 0.03 0.1 0.3 1 3}; do
    python -u prism.py --config "$PRISM_CONFIG" train-dqn --family spice --cost-weight "$w"
done
python -u prism.py --config "$PRISM_CONFIG" replay-eval --family spice
