#!/usr/bin/env bash
# Called on school from project root. GPU indices are physical. Default CPU only.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
[[ $# -ge 2 && $# -le 3 && "$1" =~ ^G_[0-9]{8}T[0-9]{6}Z$ ]] || exit 2
rid=$1
stage=$2
cards=${3:-}
base=/data/zhongxu/thinking-detection-paper
[[ "$(realpath -m "$base")" == "$base" ]] || exit 3
source "$base/env.sh" --mirror >/dev/null
set -euo pipefail
[[ "$BASE_DIR" == "$base" ]]
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE="$HF_HOME/hub" XDG_CACHE_HOME="$BASE_DIR/cache"
export PYTHONPATH="$PWD:$PWD/../p01f:$PWD/../p01e:$PWD/../p01d:$PWD/../p01"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
for dir in "$HF_HOME" "$HF_HUB_CACHE" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR" "$MODELSCOPE_CACHE" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"; do
    [[ "$dir" == "$base/"* && "$(realpath -m "$dir")" == "$base/"* ]] || exit 3
done
py="$base/envs/p01/bin/python"
root="$base/runs/P01g_A_v1/$rid"
rep="$root/report"
work="$root/private"
for d in "$root" "$work" "$rep"; do [[ "$(realpath -m "$d")" == "$d" ]] || exit 3; done
mkdir -p "$rep" "$work"
exec 8>"$work/run.lock"
flock -n 8 || { echo "RID is busy"; exit 4; }
case "$stage" in
  warm_Q|warm_S|formal_Q|formal_S|score_S) [[ "$cards" =~ ^[01]$ ]] || exit 2 ;;
  score_Q|score_L) [[ "$cards" == '0,1' ]] || exit 2 ;;
  check|joint|f9|split|lock|primary|analysis) [[ -z "$cards" ]] || exit 2 ;;
  *) exit 2 ;;
esac
if [[ -n "$cards" ]]; then
  for slot in ${cards//,/ }; do
    if [[ "$slot" == 0 ]]; then
        exec 6>"$base/runs/P01g_A_v1/gpu0.lock"; flock -n 6 || exit 4
    else
        exec 7>"$base/runs/P01g_A_v1/gpu1.lock"; flock -n 7 || exit 4
    fi
    procs=$(nvidia-smi -i "$slot" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$procs" ]] || { echo "GPU busy"; exit 4; }
  done
  "$py" -B -c 'from gpu_wait import other_processes;import sys;sys.exit(4 if other_processes(set(sys.argv[1].split(","))) else 0)' "$cards"
  export CUDA_VISIBLE_DEVICES="$cards"
fi
case "$stage" in
  check) args=(-m unittest discover -s . -p 'test_*.py' -v) ;;
  joint) args=(g0_joint.py --out "$rep" --work "$work") ;;
  f9) args=(g0_f9.py --out "$rep") ;;
  split) args=(g_split.py --out "$rep" --work "$work") ;;
  lock|primary|analysis) args=(g_run.py "$root" "$stage") ;;
  *) args=(g_run.py "$root" "${stage%_*}" "${stage#*_}") ;;
esac
start=$(date -u +%s)
log="$work/$stage-$start-$$.log"
status=0
"$py" -B "${args[@]}" >"$log" 2>&1 || status=$?
end=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\n' "$stage" "$cards" "$start" "$end" "$status" >> "$rep/stage_times.tsv"
echo "$stage status=$status elapsed=$((end-start))s, log stays private at $log"
exit "$status"
