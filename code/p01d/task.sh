#!/usr/bin/env bash
cd "$(dirname "$0")"
source runtime.sh
slots=$1
shift
[[ $slots != cpu ]] || exec "$@"
case "$slots" in 0|1|0,1) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=$slots
mkdir -p "$BASE_DIR/runs/P01d/locks"
if [[ $slots == *0* ]]; then exec 8>"$BASE_DIR/runs/P01d/locks/gpu0"; fi
if [[ $slots == *1* ]]; then exec 9>"$BASE_DIR/runs/P01d/locks/gpu1"; fi
idle() {
  local active
  active=$(nvidia-smi -i "$slots" --query-compute-apps=pid --format=csv,noheader) || return 1
  [[ -z $active ]] && "$py" -c 'from gpu_wait import other_processes; import sys; sys.exit(bool(other_processes(set(sys.argv[1].split(",")))))' "$slots"
}
while true; do
  if idle; then
    if { [[ $slots != *0* ]] || flock -n 8; } && { [[ $slots != *1* ]] || flock -n 9; } && idle; then
      exec "$@"
    fi
    if [[ $slots == *0* ]]; then flock -u 8; fi
    if [[ $slots == *1* ]]; then flock -u 9; fi
  fi
  sleep 10
done
