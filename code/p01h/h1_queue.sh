#!/usr/bin/env bash
# One resumable worker for the two generators and three local scoring pairs.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source ../p01/runtime.sh >/dev/null
root="$BASE_DIR/runs/P01h_A2/H1"
work="$root/private"
export CARD=${CARD:?set CARD to one free GPU}
exec 9>"$work/queue.lock"
flock -n 9 || { echo 'H1 already running'; exit 3; }
echo $$ > "$work/queue.pid"
status() { printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" >> "$root/report/stages.tsv"; }
stage=init
trap 'status "$stage" "exit-$?"' EXIT
step() {
  stage="$*"
  status "$stage" start
  bash h1.sh "$@" >> "$work/${stage// /_}.log" 2>&1
  status "$stage" ok
}
finished() { [[ -f "$1" ]] && grep -q '"complete": true' "$1"; }
generate() {
  if ! finished "$root/report/${1}_progress.json"; then step gen "$1"; fi
}
score() {
  local f=$1 run
  shift
  local todo=()
  for run in "$@"; do
    if ! finished "$root/report/${run}_${f}_scoring.json"; then todo+=("$run"); fi
  done
  if (( ${#todo[@]} )); then step score "$f" "${todo[@]}"; fi
}
for family in Q L S; do
  finished "$root/report/warm_${family}_scoring.json" || exit 2
done
generate Q-natural-1
for family in Q L; do score "$family" human Q-natural-1; done
step analyze primary
score S human Q-natural-1
for run in S-natural-1 Q-natural-2 Q-bridge-1 S-natural-2 S-bridge-1; do
  generate "$run"
  for family in Q L S; do score "$family" "$run"; done
  step analyze "$run"
done
stage=complete
