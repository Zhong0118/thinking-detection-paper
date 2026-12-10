#!/usr/bin/env bash
cd "$(dirname "$0")"
source runtime.sh
run=$BASE_DIR/runs/P01d
case "$1" in
pairs)
  for f in Q L; do
    bash task.sh 0,1 "$py" m1_gpu_parity_s2.py "$f" || true
  done
  for f in Q L; do
    bash task.sh 0,1 "$py" m2_templates.py "$f" base || true
  done
  ;;
smol)
  until [[ -s "$run/report/SmolLM3-3B-Base.revision" ]]; do sleep 30; done
  bash task.sh 0 "$py" m3b_cross_matrix.py lock
  bash task.sh 0 "$py" m2_templates.py S matrix
  ;;
esac
