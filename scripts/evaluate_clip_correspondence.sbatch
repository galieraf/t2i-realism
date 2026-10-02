#!/usr/bin/env bash
#SBATCH --job-name=clip_correspondence
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/clip_correspondence_%j.out
#SBATCH --error=logs/clip_correspondence_%j.err

set -euo pipefail

# Submit from the project root; create logs/ before submission.
# Native OpenAI CLIP FP16/FP32 inference works on both V100 and A100.
# For A100: sbatch --partition=amdgpulong --gres=gpu:a100:1 <this file>
CLIP_PROJECT_ROOT="${CLIP_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$CLIP_PROJECT_ROOT"
if [[ ! -f src/evaluate_clip_correspondence.py ]]; then
    echo "Submit from the project root or set CLIP_PROJECT_ROOT." >&2
    exit 1
fi

module purge
module load Python/3.12.3-GCCcore-13.3.0
export MPLCONFIGDIR="$CLIP_PROJECT_ROOT/models/evaluation_cache/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR"

echo "Job ${SLURM_JOB_ID:-local} started on $(hostname)"
nvidia-smi
exec .venv/bin/python -u src/evaluate_clip_correspondence.py --device cuda "$@"
