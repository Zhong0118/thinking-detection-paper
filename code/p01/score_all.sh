#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source runtime.sh
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
py="$P01_ENV/bin/python"
deploy_set() {
    local detector=$1 win=$2
    shift 2
    for ds in RAID HC3; do
        bash run_detector.sh "$detector" main --dataset "$ds" --windows "$win" --conditions "$@" || return $?
    done
}
deployment() {
    local win=$1
    shift
    CUDA_VISIBLE_DEVICES=0 deploy_set S1 "$win" "$@" > "$BASE_DIR/logs/scoring-$stage-S1.log" 2>&1 &
    local pid1=$!
    CUDA_VISIBLE_DEVICES=1 deploy_set S2 "$win" "$@" > "$BASE_DIR/logs/scoring-$stage-S2.log" 2>&1 &
    local pid2=$!
    local failed=0
    wait "$pid1" || failed=1
    wait "$pid2" || failed=1
    [[ $failed == 0 ]] || return 1
    for det in D1 D4 D2 D3; do
        deploy_set "$det" "$win" "$@" || return 1
    done
}
white_single() {
    local ds=$1 gpu=$2 win=$3
    "$py" gpu_wait.py "$gpu" && CUDA_VISIBLE_DEVICES="$gpu" "$py" -u whitebox.py "$ds" "$win" W1 C0 C1 C2 C3 C4
}
white_pair() {
    white_single RAID 0 "$1" > "$BASE_DIR/logs/W1-RAID-$1.log" 2>&1 &
    local a=$!
    white_single HC3 1 "$1" > "$BASE_DIR/logs/W1-HC3-$1.log" 2>&1 &
    local b=$! failed=0
    wait "$a" || failed=1
    wait "$b" || failed=1
    [[ $failed == 0 ]]
}
primary=(calibration human_test OFF ON100)
dose=(ON50 ON25)
for stage in 1 2 3 4 5 6; do
    [[ ! -e "$RUN/scoring-stage-$stage.done" ]] || continue
    echo "Starting stage $stage $(date -Is)"
    case $stage in
    1) deployment W150 "${primary[@]}"
       "$py" statistics_p01.py
       "$py" interim_report.py ;;
    2) white_pair W150 ;;
    3) deployment W150 "${dose[@]}" ;;
    4) deployment W300 "${primary[@]}" "${dose[@]}"
       white_pair W300 ;;
    5) for det in W2 W3; do for win in W150 W300; do for ds in RAID HC3; do
           "$py" gpu_wait.py 0 1
           "$py" -u whitebox.py "$ds" "$win" "$det" C0 C1 C2
       done; done; done ;;
    6) deployment full "${primary[@]}" "${dose[@]}"
       "$py" statistics_p01.py
       "$py" mechanism_stats.py
       "$py" final_report.py
       "$py" record_env.py
       "$py" verify_scoring.py 6 ;;
    esac
    date -Is > "$RUN/scoring-stage-$stage.done"
done
