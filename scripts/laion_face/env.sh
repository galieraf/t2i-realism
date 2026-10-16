#!/usr/bin/env bash
# Source from an sbatch script submitted from the repository root.
LAION_PROJECT_ROOT="${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$LAION_PROJECT_ROOT"
if [[ ! -f scripts/laion_face/laion_face_experiment.py ]]; then
    echo "Submit from the project root, or set LAION_PROJECT_ROOT." >&2
    exit 1
fi
module purge
module load Python/3.12.3-GCCcore-13.3.0
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$HOME/torch_cache}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
