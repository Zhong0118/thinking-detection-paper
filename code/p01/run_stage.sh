#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export RAY_TMPDIR="$TMPDIR" VLLM_WORKER_MULTIPROC_METHOD=spawn
dataset=$1
phase=$2
gpu=$3
shift 3
[[ -s "$RUN/revisions/Qwen3-8B.txt" && -s "$RUN/backend.txt" && -s "$RUN/splits/$dataset-$phase.jsonl" ]]
[[ ! -e "$RUN/warm-stop.json" ]]
"$P01_ENV/bin/python" -u generate.py "$dataset" "$phase" "$gpu" "$@"
