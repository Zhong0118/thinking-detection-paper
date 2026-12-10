#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
if [[ ! -x "$P01_ENV/bin/python" ]]; then
    /usr/bin/python3.10 -m venv "$P01_ENV"
fi
py="$P01_ENV/bin/python"
mkdir -p "$PIP_CACHE_DIR/wheels-p01"
export PIP_FIND_LINKS="$PIP_CACHE_DIR/wheels-p01"
sources=(https://mirrors.aliyun.com/pypi/simple/ https://pypi.mirrors.ustc.edu.cn/simple/ https://pypi.org/simple/)
install() {
    local index
    for index in "${sources[@]}"; do
        "$py" -m pip install --retries 1 --timeout 25 -i "$index" "$@" && return 0
    done
    return 1
}
install sacremoses
if [[ ${1:-} != --fallback ]] && timeout --kill-after=5s 1200 bash -c "$(declare -f install)
$(declare -p sources py)
install vllm==0.10.2 'transformers>=4.55.2,<5'"; then
    backend=vllm
else
    backend=transformers
    install 'transformers>=4.51.0,<5' 'jinja2>=3.1' scipy scikit-learn matplotlib sentencepiece protobuf
    while pgrep -u "$(id -u)" -f '[p]ython.* -u prefetch_torch.py$' >/dev/null; do
        sleep 15
    done
    shopt -s nullglob
    local_torch=("$PIP_FIND_LINKS"/torch-2.8.0-*.whl)
    if (( ${#local_torch[@]} )); then
        install "${local_torch[@]}" "$PIP_FIND_LINKS"/nvidia_*.whl "$PIP_FIND_LINKS"/triton-*.whl accelerate
    else
        install 'torch==2.8.0' accelerate
    fi
fi
echo "$backend" > "$RUN/backend.txt"
install scipy scikit-learn matplotlib sentencepiece protobuf
"$py" -m pip check
"$py" -m pip freeze > "$RUN/packages.txt"
