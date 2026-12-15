#!/usr/bin/env bash
# Pull independent GPU jobs forward. The original queue still owns every analysis.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
root=/data/zhongxu/thinking-detection-paper/runs/P01h_A2/H1
export CARD=${CARD:?set CARD to the auxiliary GPU}
exec 8>"$root/private/assist.lock"
flock -n 8 || exit 3
echo $$ > "$root/private/assist.pid"
status() { printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" >> "$root/report/worker1.tsv"; }
stage=handoff
trap 'status "$stage" "exit-$?"' EXIT
step() {
    stage="$*"
    status "$stage" start
    bash h1.sh "$@"
    status "$stage" ok
}
step score L human
while ! grep -q '"complete": true' "$root/report/Q-natural-1_progress.json"; do
    kill -0 "$(cat "$root/private/queue.pid")" || exit 2
    sleep 20
done
step score L Q-natural-1
step short L Q-natural-1
step gen S-natural-1
step short L S-natural-1
for run in Q-bridge-1 S-bridge-1; do
    step gen "$run"
    for family in Q L S; do step score "$family" "$run"; done
done
stage=assist-complete
