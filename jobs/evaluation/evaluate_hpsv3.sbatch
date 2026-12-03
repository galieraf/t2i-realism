#!/usr/bin/env bash
#SBATCH --job-name=hpsv3
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/hpsv3_%j.out
#SBATCH --error=logs/hpsv3_%j.err

set -euo pipefail

# Submit from the project root; logs/ must exist before submission.
HPS_PROJECT_ROOT="${HPS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$HPS_PROJECT_ROOT"
if [[ ! -f evaluation/evaluate_hpsv3.py ]]; then
    echo "Submit from the project root or set HPS_PROJECT_ROOT." >&2
    exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
echo "Job ${SLURM_JOB_ID:-local} started on $(hostname)"
nvidia-smi
exec bash scripts/kernel_hpsv3.sh --python evaluation/evaluate_hpsv3.py "$@"
