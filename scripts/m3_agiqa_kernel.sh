#!/usr/bin/env bash
# Start the kernel with its own compiler/CUDA environment, independent of the Jupyter server.
# --check validates startup; --register installs/repairs the Jupyter kernel entry.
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
if [[ ! -x "$M3_ENV_PREFIX/bin/python" || ! -d "$M3_ENV_PREFIX/conda-meta" ]]; then
    echo "Missing M3-AGIQA environment: $M3_ENV_PREFIX" >&2
    echo "Run: bash $M3_PROJECT_ROOT/scripts/setup_m3_agiqa_env.sh" >&2
    exit 1
fi
conda activate "$M3_ENV_PREFIX"
# Cluster startup and Conda activation scripts may reference optional unset variables.
set -u
export CUDA_HOME="${EBROOTCUDA:?The CUDA module did not set EBROOTCUDA}"
export MAX_JOBS="${MAX_JOBS:-4}"
# Preserve CUDA_VISIBLE_DEVICES assigned by Slurm. The model uses logical cuda:0.
case "${1:-}" in
    --python)
        # Reuse exactly the kernel's environment for noninteractive batch jobs.
        shift
        exec "$M3_ENV_PREFIX/bin/python" -u "$@"
        ;;
    --check)
        "$M3_ENV_PREFIX/bin/python" - <<'PY'
import os
import shutil
import sys
import ipykernel

print("Python:", sys.executable)
print("Python version:", sys.version.split()[0])
print("ipykernel:", ipykernel.__version__)
print("CUDA_HOME:", os.environ["CUDA_HOME"])
print("nvcc:", shutil.which("nvcc"))
print("C++ compiler:", os.environ.get("CXX", shutil.which("c++")))
PY
        ;;
    --register)
        "$M3_ENV_PREFIX/bin/python" - "$M3_PROJECT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
from ipykernel.kernelspec import install
from jupyter_core.paths import jupyter_data_dir

root = Path(sys.argv[1])
previous = Path(jupyter_data_dir()) / "kernels/m3-agiqa/kernel.json"
if previous.is_file():
    backup = previous.parent.parent / "m3-agiqa.kernel.json.before-launcher"
    if not backup.exists():
        backup.write_bytes(previous.read_bytes())
kernel_dir = Path(install(user=True, kernel_name="m3-agiqa", display_name="Python (M3-AGIQA)"))
spec_path = kernel_dir / "kernel.json"
spec = json.loads(spec_path.read_text())
spec["argv"] = ["/bin/bash", str(root / "scripts/m3_agiqa_kernel.sh"), "-f", "{connection_file}"]
spec_path.write_text(json.dumps(spec, indent=2) + "\n")
print(f"Registered Python (M3-AGIQA): {spec_path}")
PY
        ;;
    *)
        exec "$M3_ENV_PREFIX/bin/python" -m ipykernel_launcher "$@"
        ;;
esac
