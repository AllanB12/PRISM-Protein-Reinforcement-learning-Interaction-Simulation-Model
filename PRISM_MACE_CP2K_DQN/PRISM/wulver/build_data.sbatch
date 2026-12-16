#!/bin/bash -l
#SBATCH --job-name=prism-data
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
# Downloads and compiles all 1,701 mdCATH proteins, keeping every 20th frame of each trajectory
# (~28 GB, ~550 frames per protein; all 5 temperatures and replicas kept) and all of SPICE (~1.7 GB),
# with the same molecules and train/test split as the Windows build. Each mdCATH file is deleted once
# converted; the 37.5 GB SPICE download is deleted at the end. Peak disk use is ~67 GB (course quota: 100 GB).
# Resumable: resubmit after a timeout and it skips what is already written.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:
#   sbatch wulver/build_data.sbatch
#   sbatch --export=ALL,PRISM_FRAME_STRIDE=10 wulver/build_data.sbatch     # every 10th frame (~56 GB; peak ~95 GB)
#   sbatch --export=ALL,PRISM_MDCATH_GB=50 wulver/build_data.sbatch        # only the 192 smallest proteins
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh

curl -sSfI https://huggingface.co > /dev/null || {
    echo "This compute node cannot reach the internet. Ask hpc@njit.edu which node to download from." >&2
    exit 1
}
python -u ../../scripts/build_training_data.py --root "$PRISM_DATA" --raw "$PRISM_RAW" \
    --mdcath-gb "${PRISM_MDCATH_GB:-590}" --frame-stride "${PRISM_FRAME_STRIDE:-20}" --workers 3
rm -f "$PRISM_RAW"/spice/SPICE-2.0.1.hdf5*     # converted; systems.json is already in git
du -sh "$PRISM_DATA"/*
