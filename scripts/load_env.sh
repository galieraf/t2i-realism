#!/usr/bin/env bash
# Source this file for the main project environment.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    printf '%s\n' 'Use: source scripts/load_env.sh' >&2
    exit 1
fi

if ! type module >/dev/null 2>&1; then
    if [[ -f /etc/profile.d/lmod.sh ]]; then
        source /etc/profile.d/lmod.sh || return
    else
        source /etc/profile || return
    fi
fi
module purge || return
module load Python/3.12.3-GCCcore-13.3.0 || return

# Dedicated environments and venv creation only need the cluster Python module.
if [[ ${1:-} == --module-only ]]; then
    return 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || return
# Batch launchers that select their interpreter can skip activation.
if [[ ${1:-} != --no-activate ]]; then
    source .venv/bin/activate || return
fi

export TORCH_HOME="${TORCH_HOME:-$HOME/torch_cache}"
