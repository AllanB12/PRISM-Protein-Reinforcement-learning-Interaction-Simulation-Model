#!/bin/bash -l
#SBATCH --job-name=prism-collect
#SBATCH --output=%x.%A_%a.out
#SBATCH --error=%x.%A_%a.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
# CP2K-audited trajectories for one split, spread over an array of shards (one CP2K run of 8
# MPI ranks per shard; the MACE ensemble runs on the CPU between DFT calls). Shard i takes
# molecules i, i+N, i+2N, ... where N is the array size. Needs the ensemble (ensemble.sbatch).
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:
#   sbatch --array=0-11 wulver/collect.sbatch train     # also: valid, test
set -euo pipefail
SPLIT=${1:?Pass the split: train, valid or test}
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh cp2k
N=${SLURM_ARRAY_TASK_COUNT:-$((SLURM_ARRAY_TASK_MAX + 1))}
python -u prism.py --config "$PRISM_CONFIG" collect --family spice --split "$SPLIT" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$N"
