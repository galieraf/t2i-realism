#!/usr/bin/env bash
#SBATCH --job-name=m3_agiqa
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=34:00:00
#SBATCH --output=logs/m3_agiqa_%j.out
#SBATCH --error=logs/m3_agiqa_%j.err

set -euo pipefail

# Create logs/ before sbatch: Slurm opens logs before executing this script.
# Submit from the project root, or export M3_PROJECT_ROOT when submitting.
M3_PROJECT_ROOT="${M3_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$M3_PROJECT_ROOT"
if [[ ! -f evaluation/evaluate_m3_agiqa.py ]]; then
    echo "Submit from the project root or set M3_PROJECT_ROOT." >&2
    exit 1
fi
echo "Job ${SLURM_JOB_ID:-local} started on $(hostname)"
exec bash scripts/m3_agiqa_kernel.sh --python evaluation/evaluate_m3_agiqa.py "$@"
