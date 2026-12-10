#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source runtime.sh
for code in S1 S2; do
    bash run_detector.sh "$code" smoke
done
