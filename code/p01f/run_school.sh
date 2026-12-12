#!/usr/bin/env bash
# Run from the school checkout. GPU stages only accept explicit physical slots.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
[[ $# == 2 || $# == 3 ]] || { echo 'run_school.sh RID stage [0,1|0|1]'; exit 2; }
base=/data/zhongxu/thinking-detection-paper
[[ "$(realpath -m "$base")" == "$base" ]] || exit 3
source "$base/env.sh" --mirror >/dev/null
set -euo pipefail
[[ "$BASE_DIR" == "$base" ]]
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE="$HF_HOME/hub" XDG_CACHE_HOME="$BASE_DIR/cache"
export PYTHONPATH="$PWD:$PWD/../p01e:$PWD/../p01d:$PWD/../p01"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
for dir in "$HF_HOME" "$HF_HUB_CACHE" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR" "$MODELSCOPE_CACHE" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"; do
    [[ "$dir" == "$base/"* && "$(realpath -m "$dir")" == "$base/"* ]] || exit 3
done
exec "$base/envs/p01/bin/python" -B run.py "$@"
