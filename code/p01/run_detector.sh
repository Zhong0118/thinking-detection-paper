#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
if [[ "$1" == S* ]]; then
    python3 gpu_wait.py "${CUDA_VISIBLE_DEVICES:-0}"
else
    python3 gpu_wait.py 0 1
fi
nvidia-smi
exec "$P01_ENV/bin/python" -u deploy.py "$@"
