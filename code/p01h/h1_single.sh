#!/usr/bin/env bash
# Single school worker. Use the isolated generation environment only for decoding.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source ../p01/runtime.sh >/dev/null
export H="$BASE_DIR/runs/P01h_A2"
export PYTHONPATH="$PWD:$BASE_DIR/envs/p01h-deps:$PWD/../p01g:$PWD/../p01f:$PWD/../p01e:$PWD/../p01d:$PWD/../p01"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
py="$P01_ENV/bin/python"
stage=$1
shift
case "$stage" in
  decode|gen) py="$BASE_DIR/envs/p01h-vllm/bin/python" ;;
esac
case "$stage" in
  decode|gen|score|short)
    card=${CARD:?specify a free GPU index}
    [[ "$card" =~ ^[0-9]+$ ]]
    [[ -z "$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU $card busy"; exit 4; }
    export CUDA_VISIBLE_DEVICES="$card" ;;
esac
if [[ "$stage" == analyze && ( "$1" == primary || "$1" == S-natural-1 ) ]]; then
    "$py" -Bu h1_analyze.py "$1"
    run=$1
    if [[ "$run" == primary ]]; then run=Q-natural-1; fi
    for f in Q L; do
        bash h1.sh short "$f" "$run"
    done
    exec "$py" -Bu h1_analyze.py "$run-W100"
fi
exec "$py" -Bu "h1_$stage.py" "$@"
