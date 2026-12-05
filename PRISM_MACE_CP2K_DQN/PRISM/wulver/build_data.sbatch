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
# Downloads and compiles SPICE (all of it) plus the smallest mdCATH proteins up to
# PRISM_MDCATH_GB of downloads, with the same molecules and train/test split as the Windows build.
# Each mdCATH file is deleted once converted; the 37.5 GB SPICE download is deleted at the end.
# Resumable: resubmit after a timeout and it skips what is already written.
# Usage, from PRISM_MACE_CP2K_DQN/PRISM:
#   sbatch wulver/build_data.sbatch                                # default 50 GB of mdCATH (~45 GB on disk)
#   sbatch --export=ALL,PRISM_MDCATH_GB=590 wulver/build_data.sbatch   # the full 1,701 proteins (~530 GB)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source wulver/env.sh

curl -sSfI https://huggingface.co > /dev/null || {
    echo "This compute node cannot reach the internet. Ask hpc@njit.edu which node to download from." >&2
    exit 1
}
python -u ../../scripts/build_training_data.py --root "$PRISM_DATA" --raw "$PRISM_RAW" \
    --mdcath-gb "${PRISM_MDCATH_GB:-50}" --workers 3
rm -f "$PRISM_RAW"/spice/SPICE-2.0.1.hdf5*     # converted; systems.json is already in git
du -sh "$PRISM_DATA"/*
