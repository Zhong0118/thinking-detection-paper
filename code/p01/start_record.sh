#!/usr/bin/env bash
set -e
source /data/zhongxu/thinking-detection-paper/env.sh --mirror
set -u -o pipefail

design_sha=${1:?pass the SHA-256 of the Mac execution sheet}
[[ $design_sha =~ ^[0-9a-f]{64}$ ]]
run_dir="$BASE_DIR/runs/P01"
report="$run_dir/report/env.md"
mkdir -p "$run_dir/report" "$BASE_DIR/logs"
if [[ -f "$report" ]] && grep -Fxq -- "- 执行单 SHA-256：$design_sha" "$report"; then
    exit 0
fi
if [[ -f "$report" ]]; then
    mkdir -p "$run_dir/history/first"
    cp -n "$report" "$run_dir/history/first/env.md"
fi

gpu_snapshot=$(nvidia-smi)
gpu_pids=$(awk '$1 == "|" && $2 ~ /^[0-9]+$/ && $5 ~ /^[0-9]+$/ {print $5}' \
    <<<"$gpu_snapshot" | sort -un | paste -sd , -)
{
    echo '# P01 环境记录'
    echo
    printf -- '- 执行单 SHA-256：%s\n' "$design_sha"
    echo "- 启动记录时间：$(date -Is)"
    echo "- 主机与账户：$(hostname)，$(id -un)"
    echo "- 网络与缓存：env.sh --mirror，HF_ENDPOINT=$HF_ENDPOINT，HF_HOME=$HF_HOME"
    echo
    echo '## 启动时的 GPU 状态'
    echo
    echo '~~~text'
    echo "$gpu_snapshot"
    if [[ -n "$gpu_pids" ]]; then
        LC_ALL=C ps -o user,pid,lstart,etime,comm -p "$gpu_pids"
    fi
    echo '~~~'
} > "$report"
