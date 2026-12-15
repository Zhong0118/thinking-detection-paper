#!/usr/bin/env bash
# Run a single named script from the school checkout. No GPU visible except for rescore.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source /data/zhongxu/thinking-detection-paper/env.sh --mirror >/dev/null
export PYTHONPATH="$PWD:$BASE_DIR/envs/p01h-deps:$PWD/../p01g:$PWD/../p01f:$PWD/../p01e:$PWD/../p01d:$PWD/../p01"
export H="$BASE_DIR/runs/P01h_A2"
export XDG_CACHE_HOME="$BASE_DIR/cache" MPLCONFIGDIR="$BASE_DIR/cache/matplotlib"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$H/private" "$H/report"
case "$1" in
    sources|templates) ;;
    *) export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 ;;
esac
if [[ "$1" == rescore ]]; then
    export CUDA_VISIBLE_DEVICES="${CARD:?Set CARD to one free GPU index}"
fi
script="$1.py"
shift
exec "$BASE_DIR/envs/p01/bin/python" -B "$script" "$@"
