#!/usr/bin/env bash
#SBATCH --job-name=laion_blip_captions
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/laion_blip_captions_%j.out
#SBATCH --error=logs/laion_blip_captions_%j.err

set -euo pipefail
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
LAION_BLIP_PYTHON="${LAION_BLIP_PYTHON:-.venv-blip/bin/python}"
if [[ ! -x "$LAION_BLIP_PYTHON" ]]; then
    echo "Create .venv-blip with experiments/laion_face/requirements-blip.txt first (see BLIP_README.md)." >&2
    exit 2
fi
nvidia-smi
exec "$LAION_BLIP_PYTHON" -u experiments/laion_face/caption_laion_face_blip.py --device cuda "$@"
