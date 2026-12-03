#!/usr/bin/env bash
#SBATCH --job-name=fg_iaa
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/fg_iaa_%j.out
#SBATCH --error=logs/fg_iaa_%j.err

set -euo pipefail

# Submit from the project root; create logs/ before sbatch opens its log files.
FG_PROJECT_ROOT="${FG_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$FG_PROJECT_ROOT"
if [[ ! -f evaluation/evaluate_fg_iaa.py ]]; then
    echo "Submit from the project root or set FG_PROJECT_ROOT." >&2
    exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
echo "Job ${SLURM_JOB_ID:-local} started on $(hostname)"
nvidia-smi
exec bash scripts/kernel_fg_iaa.sh --python evaluation/evaluate_fg_iaa.py "$@"
