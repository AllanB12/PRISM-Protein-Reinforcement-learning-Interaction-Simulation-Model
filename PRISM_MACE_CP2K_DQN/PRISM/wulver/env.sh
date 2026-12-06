# Sourced by every PRISM job on Wulver (DS-492 course account):  source wulver/env.sh [cp2k]
# Run from PRISM_MACE_CP2K_DQN/PRISM. Pass "cp2k" to load CP2K instead of the CUDA toolchain
# (only the RL job needs it). Override any path below by exporting it before sbatch.

# module and conda activate trip over `set -eu`; relax it here and restore the caller's options.
_prism_flags=$-
set +eu
_prism_restore() { case $_prism_flags in *e*) set -e;; esac; case $_prism_flags in *u*) set -u;; esac; }
_prism_fail() { echo "$1" >&2; _prism_restore; }

export PRISM_HOME=${PRISM_HOME:-/course/2026/fall/ds/492/mx6/$LOGNAME}   # course rule: all work lives here
export PRISM_DATA=${PRISM_DATA:-$PRISM_HOME/PRISM_data/DATAPATH}         # compiled dataset
export PRISM_RAW=${PRISM_RAW:-$PRISM_HOME/PRISM_data/raw}                # downloads (deleted after converting)
export PRISM_ENV=${PRISM_ENV:-$PRISM_HOME/envs/prism}                    # conda env (not ~/.conda: home quota)
export CONDA_PKGS_DIRS=$PRISM_HOME/.conda_pkgs
export PIP_CACHE_DIR=$PRISM_HOME/.pip_cache
export HF_HOME=$PRISM_HOME/.hf_cache                                     # keeps Hugging Face out of ~/.cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True                   # less fragmentation on 10 GB slices

module purge > /dev/null 2>&1
module load wulver Miniforge3
# Batch jobs never ran `conda init`; this defines the `conda activate` shell function.
eval "$(conda shell.bash hook)"
if [ "${1:-}" = cp2k ]; then
    # CP2K's toolchain (foss/2025a, GCC 14) conflicts with GCC/13.3.0, so it replaces it here.
    # PyTorch wheels bundle their own CUDA, so MACE still runs on the GPU without the CUDA module.
    module load foss/2025a CP2K/2025.2
    CP2K_EXE=$(command -v cp2k.psmp || command -v cp2k.popt || true)
    [ -n "$CP2K_EXE" ] || { _prism_fail "CP2K module loaded but no cp2k.psmp/cp2k.popt on PATH"; return 1; }
    # BASIS_MOLOPT / POTENTIAL live in CP2K's data folder; EasyBuild sets EBROOTCP2K.
    export CP2K_DATA_DIR=${CP2K_DATA_DIR:-${EBROOTCP2K:+$EBROOTCP2K/data}}
    export OMP_NUM_THREADS=1
    # One MPI rank per Slurm task; the Python driver shares a core with rank 0.
    export PRISM_CP2K_COMMAND="mpirun -np ${SLURM_NTASKS:-1} $CP2K_EXE -s"
else
    module load GCC/13.3.0 CUDA/12.6.0      # as in the DS-492 quick-start
fi
if [ -z "${PRISM_NO_ACTIVATE:-}" ]; then
    conda activate "$PRISM_ENV" || { _prism_fail "No conda env at $PRISM_ENV; run wulver/setup.sh first"; return 1; }
    # The CP2K module brings its own Python, which can land ahead of the env on PATH
    # (conda skips re-activating an env that is already active). Put the env first.
    export PATH="$PRISM_ENV/bin:$PATH"
    unset PYTHONPATH PYTHONHOME
    [ "$(command -v python)" = "$PRISM_ENV/bin/python" ] || {
        _prism_fail "python is $(command -v python), expected $PRISM_ENV/bin/python"; return 1; }
fi
_prism_restore

# config.json stays the single place to tune settings; the copy only swaps in cluster paths.
# Each Slurm job gets its own copy ($PRISM_CONFIG): many jobs start at once, and GPU jobs (no
# CP2K command) must not overwrite the copy a CP2K job is about to read. Writes are atomic.
# config.wulver.json is still written for interactive use and for jobs submitted earlier.
export PRISM_CONFIG=${SLURM_JOB_ID:+.config.wulver.$SLURM_JOB_ID.json}
export PRISM_CONFIG=${PRISM_CONFIG:-config.wulver.json}
python - <<'EOF'
import json, os
cfg = json.load(open("config.json"))
cfg["data_root"] = os.environ["PRISM_DATA"]
if os.environ.get("PRISM_CP2K_COMMAND"):
    cfg["cp2k"]["command"] = os.environ["PRISM_CP2K_COMMAND"]
if os.environ.get("PRISM_OUTPUT_DIR"):        # e.g. outputs_smoke for the smoke test
    cfg["output_dir"] = os.environ["PRISM_OUTPUT_DIR"]
for name in {os.environ["PRISM_CONFIG"], "config.wulver.json"}:
    tmp = f"{name}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(cfg, fh, indent=2)
    os.replace(tmp, name)
EOF
echo "PRISM env: data=$PRISM_DATA  conda=$PRISM_ENV  cp2k=${PRISM_CP2K_COMMAND:-not loaded}  config=$PRISM_CONFIG"
