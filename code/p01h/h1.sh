#!/usr/bin/env bash
# Dispatch to the original frozen worker. Both cards use the same output locks.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
root=/data/zhongxu/thinking-detection-paper/runs/P01h_A2/H1
work="$root/private"
finished() { [[ -f "$1" ]] && grep -q '"complete": true' "$1"; }

once() (
    local key=$1 report=$2
    shift 2
    # Match the lock already held by the first L human scoring process.
    if [[ "$key" == score-L-human ]]; then
        exec 7>"$work/worker1.lock"
    else
        exec 7>"$work/job-$key.lock"
    fi
    flock 7
    finished "$root/report/$report" && exit 0
    bash h1_single.sh "$@"
    finished "$root/report/$report"
)

case "$1" in
    gen) once "gen-$2" "${2}_progress.json" "$@" ;;
    score)
        family=$2
        shift 2
        for run in "$@"; do
            once "score-$family-$run" "${run}_${family}_scoring.json" score "$family" "$run"
        done ;;
    # Each W100 call also fills the shared human pool of its own scoring family.
    short) once "short-$2" "${3}-W100_${2}_scoring.json" "$@" ;;
    *) exec bash h1_single.sh "$@" ;;
esac
