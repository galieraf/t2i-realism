#!/usr/bin/env bash
# Run from a cluster terminal. This installs dependencies and a kernel, but never runs a model.
set -eo pipefail
if ! type module >/dev/null 2>&1; then
    if [[ -f /etc/profile.d/lmod.sh ]]; then
        source /etc/profile.d/lmod.sh
    else
        source /etc/profile
    fi
fi
module purge
module load Anaconda3/2024.02-1 CUDA/12.1.1
eval "$(conda shell.bash hook)"
M3_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
M3_ENV_PREFIX="$M3_PROJECT_ROOT/.conda-m3-agiqa"
if [[ ! -d "$M3_ENV_PREFIX/conda-meta" ]]; then
    conda create --yes --prefix "$M3_ENV_PREFIX" --override-channels -c conda-forge \
        python=3.11 pip gcc_linux-64=11 gxx_linux-64=11
fi
conda activate "$M3_ENV_PREFIX"
set -u
export CUDA_HOME="${EBROOTCUDA:?The CUDA module did not set EBROOTCUDA}"
python -m pip install pip==24.2 setuptools==73.0.1 wheel==0.44.0
python -m pip install torch==2.2.0 torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$M3_PROJECT_ROOT/requirements-m3-agiqa.txt"
python -m pip check
bash "$M3_PROJECT_ROOT/scripts/m3_agiqa_kernel.sh" --check
bash "$M3_PROJECT_ROOT/scripts/m3_agiqa_kernel.sh" --register
