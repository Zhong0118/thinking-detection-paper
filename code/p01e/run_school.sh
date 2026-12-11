#!/usr/bin/env bash
# Run exactly one stage (or cpu for the four independent CPU stages).
set -eo pipefail
umask 077
cd "$(dirname "$0")"
rid=${1:-}
stage=${2:-}
slots=${3:-}
[[ "$rid" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || { echo 'Use a unique alphanumeric run id'; exit 2; }
case "$stage" in
  check|cpu|tables|a1|smol|s2|s1|old-m4|m4-summary|status|export-cpu|export-full) [[ -z "$slots" ]] || exit 2 ;;
  smol-warm|m4-warm|m4-generate) [[ "$slots" == 0 || "$slots" == 1 ]] || exit 2 ;;
  m4-score) [[ "$slots" == 0,1 ]] || exit 2 ;;
  *) echo 'Unknown stage'; exit 2 ;;
esac
set +e
source /data/zhongxu/thinking-detection-paper/env.sh --mirror >/dev/null
source_rc=$?
((source_rc==0)) || exit "$source_rc"
set -euo pipefail
[[ "$BASE_DIR" == /data/zhongxu/thinking-detection-paper ]]
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE="$HF_HOME/hub" XDG_CACHE_HOME="$BASE_DIR/cache"
export PYTHONPATH="$PWD:$PWD/../p01d:$PWD/../p01"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
for dir in "$HF_HOME" "$TMPDIR" "$MODELSCOPE_CACHE" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"; do
  [[ "$dir" == "$BASE_DIR/"* ]] && [[ "$(realpath -m "$dir")" == "$BASE_DIR/"* ]] || exit 3
done
py="$BASE_DIR/envs/p01/bin/python"
root="$BASE_DIR/runs/P01e_A_v2"
run="$root/$rid"
report="$run/report"
private="$run/private"
for dir in "$root" "$run" "$report" "$private" "$run/state" "$run/logs"; do
  [[ "$(realpath -m "$dir")" == "$dir" ]] || { echo "Refusing linked output $dir"; exit 3; }
done
mkdir -p "$report" "$private" "$run/logs" "$run/state"
if [[ "$stage" == status ]]; then
  find "$run/state" -type f -name '*.status' -print -exec cat {} \;
  exit 0
fi
if [[ "$stage" == export-* ]]; then
  exec "$py" -B collect.py --run "$run" --scope "${stage#export-}"
fi
if [[ "$stage" == cpu ]]; then
  bash run_school.sh "$rid" check
  failed=0
  for s in tables a1 smol old-m4 s2 s1; do
    bash run_school.sh "$rid" "$s" || failed=1
  done
  exit "$failed"
fi
exec 6>"$run/state/$stage.lock"
flock -n 6 || { echo 'Stage already running'; exit 75; }
exec 7>"$run/state/init.lock"
flock 7
"$py" -B preflight.py --base "$BASE_DIR" --run "$run"
flock -u 7
state="$run/state/$stage.status"
check_done() { [[ -f "$run/state/$1.status" ]] && grep -q '^OK ' "$run/state/$1.status"; }
if check_done "$stage"; then
  (cd "$report" && sha256sum -c "$run/state/$stage.sha256" >/dev/null)
  echo "$stage already complete and verified"
  exit 0
fi
if [[ "$stage" != check ]]; then
  check_done check || { echo 'Run check first'; exit 4; }
fi
case "$stage" in
  m4-generate) check_done m4-warm || { echo 'Warm must pass'; exit 4; } ;;
  m4-score) check_done m4-generate || exit 4 ;;
  m4-summary) check_done m4-score || exit 4 ;;
  smol-warm) check_done smol || { echo 'Missing trace audit'; exit 4; } ;;
esac
record() {
  printf '%s %s pid=%s\n' "$1" "$(date -u +%FT%TZ)" "$$" > "$state.tmp"
  mv "$state.tmp" "$state"
}
finish() {
  rc=$?
  if (( rc )); then record "FAILED-$rc"; else record OK; fi
}
trap finish EXIT
record RUNNING
log="$run/logs/$stage.log"
exec >>"$log" 2>&1
printf "%s %s pid=%s gpu=%s\n" "$stage" "$(date -u +%FT%TZ)" "$$" "${slots:-cpu}" >> "$run/state/starts.txt"
echo "$(date -u +%FT%TZ) $stage"
if [[ -n "$slots" ]]; then
  export CUDA_VISIBLE_DEVICES="$slots"
  if [[ "$slots" == *0* ]]; then exec 8>"$root/gpu0.lock"; flock -n 8 || exit 75; fi
  if [[ "$slots" == *1* ]]; then exec 9>"$root/gpu1.lock"; flock -n 9 || exit 75; fi
  for gpu in ${slots//,/ }; do
    active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$active" ]] || { echo "GPU $gpu busy"; exit 75; }
  done
  "$py" -B -c 'from gpu_wait import other_processes; import sys; sys.exit(75 if other_processes(set(sys.argv[1].split(","))) else 0)' "$slots"
fi
dest="$report/$stage"
mkdir -p "$dest"
case "$stage" in
  check) "$py" -B -m unittest discover -s . -p 'test_*.py' -v
         printf 'unit_tests_passed\n' > "$dest/tests.txt" ;;
  tables) "$HOME/.conda/envs/zx/bin/python" -B table_audit.py --source "$BASE_DIR/runs/P01d/report" --out "$dest" ;;
  a1) "$py" -B a1_contrasts.py --base "$BASE_DIR" --out "$dest" --reps 5000 --seed 20261212 ;;
  s2|s1) "$py" -B s2_recheck.py --base "$BASE_DIR" --out "$dest" --reps 2000 --detector "${stage^^}" ;;
  old-m4) "$py" -B old_outline.py --base "$BASE_DIR" --out "$dest" ;;
  smol|smol-warm)
       mode=audit
       if [[ "$stage" == smol-warm ]]; then mode=warm; fi
       "$py" -B smol_audit.py --base "$BASE_DIR" --out "$dest" --work "$private" --stage "$mode" ;;
  m4-*) "$py" -B m4_repair.py --base "$BASE_DIR" --out "$dest" --work "$private/m4" --stage "${stage#m4-}" --reps 5000 ;;
esac
(cd "$report" && find "$stage" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) > "$run/state/$stage.sha256"
test -s "$run/state/$stage.sha256"
echo "$(date -u +%FT%TZ) done"
