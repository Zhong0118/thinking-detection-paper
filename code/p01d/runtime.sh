source /data/zhongxu/thinking-detection-paper/env.sh --mirror >/dev/null
set -euo pipefail
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_XET=1
export XDG_CACHE_HOME="$BASE_DIR/cache" TORCH_HOME="$BASE_DIR/cache/torch" TRITON_CACHE_DIR="$BASE_DIR/cache/triton" CUDA_CACHE_PATH="$BASE_DIR/cache/cuda" MPLCONFIGDIR="$BASE_DIR/cache/matplotlib" NUMBA_CACHE_DIR="$BASE_DIR/cache/numba"
for dir in "$HF_HOME" "$MODELSCOPE_CACHE" "$PIP_CACHE_DIR" "$TMPDIR"; do [[ "$dir" == "$BASE_DIR/"* ]]; done
export PYTHONPATH="$PWD:$PWD/../p01"
py="$BASE_DIR/envs/p01/bin/python"
export TORCHINDUCTOR_CACHE_DIR="$BASE_DIR/cache/torchinductor" TORCH_EXTENSIONS_DIR="$BASE_DIR/cache/torch_extensions"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
