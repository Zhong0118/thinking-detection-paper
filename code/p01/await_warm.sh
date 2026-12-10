#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
dataset=$1
gpu=$2
while [[ ! -s "$RUN/revisions/Qwen3-8B.txt" || ! -s "$RUN/backend.txt" || ! -s "$RUN/splits/$dataset-warm.jsonl" ]]; do
    if [[ -e "$RUN/warm-stop.json" ]]; then exit 9; fi
    sleep 20
done
exec bash run_stage.sh "$dataset" warm "$gpu" OFF ON100
