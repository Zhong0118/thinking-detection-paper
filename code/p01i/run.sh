#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export BASE_DIR=/data/zhongxu/thinking-detection-paper
B=$BASE_DIR
export H=$B/runs/P01h_A2
[[ "$1" =~ ^I_[0-9]{8}T[0-9]{6}Z$ ]] || exit 1
export OUT=$B/runs/P01i_decision_v1/$1
shift
export TMPDIR=$OUT/private/tmp XDG_CACHE_HOME=$B/cache TORCH_HOME=$B/cache/torch TRITON_CACHE_DIR=$B/cache/triton
export HF_HOME=$B/hf_cache HF_HUB_CACHE=$B/hf_cache/hub HF_DATASETS_CACHE=$B/hf_cache/datasets HF_MODULES_CACHE=$B/hf_cache/modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MPLCONFIGDIR=$B/cache/matplotlib CUDA_CACHE_PATH=$B/cache/cuda TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD:$B/envs/p01h-deps:$PWD/../p01h:$PWD/../p01g:$PWD/../p01f:$PWD/../p01e:$PWD/../p01d:$PWD/../p01"
mkdir -p "$TMPDIR" "$OUT/report" "$OUT/private/logs"
case "$1" in
  inventory|prepare_views|choice_pool|diagnose|check_i|gpu_queue|finalize|plan_scores) ;;
  score) [[ "$3" == GPU-* ]] || exit 2; export CUDA_VISIBLE_DEVICES="$3" ;;
  *) exit 2 ;;
esac
stage=$1;shift
exec "$B/envs/p01/bin/python" -Bu "$stage.py" "$@"
