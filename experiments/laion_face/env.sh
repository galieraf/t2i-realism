#!/usr/bin/env bash
# Source from an sbatch script submitted from the repository root.
LAION_PROJECT_ROOT="${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$LAION_PROJECT_ROOT"
if [[ ! -f experiments/laion_face/laion_face_experiment.py ]]; then
    echo "Submit from the project root, or set LAION_PROJECT_ROOT." >&2
    exit 1
fi
source scripts/load_env.sh --no-activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
