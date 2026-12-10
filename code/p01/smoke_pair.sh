#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source runtime.sh
touch "$RUN/smoke-uses-both"
trap 'rm -f "$RUN/smoke-uses-both"' EXIT
while pgrep -u "$(id -u)" -f '[p]ython -u generate.py' >/dev/null; do sleep 3; done
for code in "$@"; do
    if [[ ! -s "$RUN/smoke/$code.json" ]]; then
        bash run_detector.sh "$code" smoke
    fi
done
