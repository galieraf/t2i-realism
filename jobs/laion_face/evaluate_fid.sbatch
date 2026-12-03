#!/usr/bin/env bash
#SBATCH --job-name=laion_keep1k_fid
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/laion_keep1k_fid_%j.out
#SBATCH --error=logs/laion_keep1k_fid_%j.err

set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch jobs/laion_face/evaluate_fid.sbatch MODEL [FID options]" >&2
    exit 2
fi
LAION_GENERATOR="$1"
shift
case "$LAION_GENERATOR" in
    SD1.4|SD3.5|FLUX.2_klein_9B) ;;
    *) echo "Unknown generator: $LAION_GENERATOR" >&2; exit 2 ;;
esac
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
nvidia-smi
exec .venv/bin/python -u experiments/laion_face/evaluate_laion_face_fid.py \
    --generated-dir "data/generated/laion_face_keep1k_v1/512/$LAION_GENERATOR" \
    --output-dir "outputs/laion_face_keep1k_v1/512/$LAION_GENERATOR" "$@"
