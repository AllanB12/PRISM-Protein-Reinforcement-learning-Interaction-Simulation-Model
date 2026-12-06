#!/bin/bash -l
#SBATCH --job-name=prism-rlsmoke
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
# Smoke test of the whole RL pipeline before the big runs: one molecule per split (shard 0 of
# 24), a DQN at one cost weight, and replay-eval. Writes to outputs_smoke/ so nothing leaks into
# the real data; reuses the trained ensemble from outputs/spice/ensemble.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:  sbatch wulver/rl.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PRISM_OUTPUT_DIR=outputs_smoke
mkdir -p outputs_smoke/spice
ln -sfn "$PWD/outputs/spice/ensemble" outputs_smoke/spice/ensemble
source wulver/env.sh cp2k
run() { python -u prism.py --config "$PRISM_CONFIG" "$@"; }
for split in train valid test; do
    run collect --family spice --split "$split" --shard 0 --num-shards 24
done
run train-dqn --family spice --cost-weight 0.1
run replay-eval --family spice
echo "Smoke test OK"
