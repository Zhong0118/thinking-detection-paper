#!/usr/bin/env bash
cd "$(dirname "$0")"
source runtime.sh
run=$BASE_DIR/runs/P01d
cpu=$HOME/.conda/envs/zx/bin/python
count_json() { find "$1" -maxdepth 1 -name '*.json' -type f 2>/dev/null | wc -l; }
wait_for_files() {
  for file in "$@"; do
    until [[ -s "$run/$file" ]]; do sleep 45; done
  done
}
case "$1" in
single_alternate)
  bash task.sh 1 "$py" m3b_cross_matrix.py lock || true
  bash task.sh 1 "$py" m1_gpu_parity_s2.py S2 || true
  if [[ -s "$run/report/primary_algorithm.json" ]]; then
    bash task.sh 1 "$py" m2_templates.py S matrix || true
    wait_for_files completed/smollm3_generation
    bash task.sh 1 "$py" m2_templates.py S smolgen
  fi
  ;;
s2_report)
  wait_for_files completed/S2
  "$cpu" build_p01d_report.py s2
  ;;
parity_report)
  wait_for_files audit/mask.jsonl report/parity_Q.md report/parity_L.md
  "$cpu" build_p01d_report.py parity
  ;;
templates_report)
  wait_for_files completed/base_Q completed/base_L
  "$cpu" build_p01d_report.py m2
  ;;
matrix_report)
  wait_for_files completed/base_Q completed/base_L completed/matrix_S completed/smolgen_Q completed/smolgen_S completed/smolgen_L
  "$py" m3b_cross_matrix.py stats
  "$py" m3b_cross_matrix.py title_dedup
  ;;
final_report)
  exec 7>"$run/locks/final_report"
  flock -n 7 || exit 0
  wait_for_files report/m1_parity_and_mask.md report/m2_template_decomp.csv \
    report/m2_template_decomp_title_dedup.csv report/m2_m3_cache_audit.json \
    report/m3_cross_matrix.csv report/m3_cross_matrix_title_dedup.csv \
    report/m4_outline_vs_think.csv report/m4_mask_effect.csv \
    report/m5_dir_b_baseline.csv report/m1_s2_raid_3protocols_title_dedup.csv
  "$cpu" build_p01d_report.py final
  ;;
baseline_report)
  wait_for_files dir_b/AdaLoc.csv dir_b/GigaCheck.csv dir_b/DAMASHA-RMC.csv
  "$cpu" build_p01d_report.py b
  ;;
smol_answers)
  until [[ -s "$run/report/primary_algorithm.json" && $(count_json "$run/generations/test/OFF") -eq 120 && $(count_json "$run/generations/test/ON100") -eq 120 ]]; do sleep 45; done
  for family in "$2"; do
    slots=0,1
    [[ $family != S ]] || slots=0
    bash task.sh "$slots" "$py" m2_templates.py "$family" smolgen
  done
  ;;
outline)
  until [[ $(count_json "$run/outline/body") -eq 120 ]]; do sleep 45; done
  bash task.sh 0,1 "$py" m4_outline.py score
  "$cpu" build_p01d_report.py m4
  ;;
esac
