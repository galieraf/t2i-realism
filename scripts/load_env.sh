#!/bin/bash

module purge
module load Python/3.12.3-GCCcore-13.3.0

cd "$HOME/projects/t2i-realism" || exit 1
source .venv/bin/activate

export HF_HOME="$HOME/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$HOME/torch_cache"

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" outputs data/generated
