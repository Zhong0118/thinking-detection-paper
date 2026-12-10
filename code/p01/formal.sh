#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source runtime.sh
while true; do
    while [[ -e "$RUN/smoke-uses-both" ]]; do sleep 5; done
    status=0
    bash run_stage.sh "$1" test "$2" OFF ON100 ON100-B ON50 ON25 || status=$?
    [[ $status == 75 ]] || exit "$status"
done
