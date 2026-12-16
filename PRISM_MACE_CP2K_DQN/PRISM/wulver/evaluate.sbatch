#!/bin/bash -l
#SBATCH --job-name=prism-eval
#SBATCH --output=%x.%A_%a.out
#SBATCH --error=%x.%A_%a.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
# Closed-loop check: each policy in data.evaluation_policies drives its own trajectory on held-out
# molecules, audited by CP2K at every step and compared with the always-DFT trajectory.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch --array=0-3 wulver/evaluate.sbatch
#   another batch:  sbatch --array=0-19 wulver/evaluate.sbatch --tag regressor --policies always-dft regressor:0.4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh cp2k
N=${SLURM_ARRAY_TASK_COUNT:-$((SLURM_ARRAY_TASK_MAX + 1))}
python -u prism.py --config "$PRISM_CONFIG" evaluate --family spice \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$N" "$@"
