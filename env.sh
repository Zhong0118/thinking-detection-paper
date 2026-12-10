#!/usr/bin/env bash
# Unified environment loader for school (HF cache on /data, Clash reverse tunnel, hf-mirror, GitHub).
#
# Usage on school:
#   source /data/zhongxu/thinking-detection-paper/env.sh            # auto: Clash proxy if 17897 alive, else hf-mirror (no token)
#   source /data/zhongxu/thinking-detection-paper/env.sh --proxy    # force Mac Clash reverse proxy -> official huggingface.co (loads HF_TOKEN) + GitHub
#   source /data/zhongxu/thinking-detection-paper/env.sh --mirror   # force hf-mirror.com (explicitly UNSETS HF_TOKEN for safety)
#
# To open the Mac -> school Clash reverse tunnel from Mac terminal:
#   ssh -fNT -R 17897:127.0.0.1:12321 school
# (If Mac FlClash/Clash listens on another port such as 7890 or 7897, replace 12321 with that port.)
# To close the tunnel from Mac terminal:
#   pkill -f "17897:127.0.0.1:"

BASE_DIR="/data/zhongxu/thinking-detection-paper"
export BASE_DIR
export HF_HOME="$BASE_DIR/hf_cache"
export HUGGINGFACE_HUB_CACHE="$BASE_DIR/hf_cache/hub"
export HF_DATASETS_CACHE="$BASE_DIR/hf_cache/datasets"
export MODELSCOPE_CACHE="$BASE_DIR/ms_cache"
export PIP_CACHE_DIR="$BASE_DIR/pip_cache"
export TMPDIR="$BASE_DIR/tmp"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONDONTWRITEBYTECODE="1"

mkdir -p "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$MODELSCOPE_CACHE" "$PIP_CACHE_DIR" "$TMPDIR"

MODE="${1:-auto}"

_tunnel_alive() {
    (echo > /dev/tcp/127.0.0.1/17897) >/dev/null 2>&1
}

_load_secret_env() {
    local env_file=""
    if [ -f "$BASE_DIR/.env.local" ]; then
        env_file="$BASE_DIR/.env.local"
    elif [ -f "$(dirname "${BASH_SOURCE[0]}")/.env.local" ]; then
        env_file="$(dirname "${BASH_SOURCE[0]}")/.env.local"
    fi
    if [ -n "$env_file" ]; then
        set -a
        # shellcheck disable=SC1090
        source "$env_file"
        set +a
        if [ -n "${HF_TOKEN:-}" ]; then
            export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
        fi
    fi
}

if [ "$MODE" = "--proxy" ] || { [ "$MODE" = "auto" ] && _tunnel_alive; }; then
    if [ -f "$HOME/proxy_on.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/proxy_on.sh" >/dev/null
    else
        export http_proxy="http://127.0.0.1:17897"
        export https_proxy="http://127.0.0.1:17897"
        export HTTP_PROXY="$http_proxy"
        export HTTPS_PROXY="$https_proxy"
        export no_proxy="localhost,127.0.0.1,::1"
        export NO_PROXY="$no_proxy"
    fi
    unset HF_ENDPOINT
    _load_secret_env
    echo "[env.sh] MODE=proxy (127.0.0.1:17897 -> official huggingface.co & github.com) | HF_TOKEN=$([ -n "${HF_TOKEN:-}" ] && echo SET || echo UNSET)"
else
    if [ -f "$HOME/proxy_off.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/proxy_off.sh" >/dev/null
    else
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    fi
    # Security rule: NEVER send real HF_TOKEN to third-party hf-mirror.com
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    export HF_ENDPOINT="https://hf-mirror.com"
    echo "[env.sh] MODE=mirror (HF_ENDPOINT=https://hf-mirror.com, direct github.com) | HF_TOKEN=UNSET (protected)"
    echo "[env.sh] Need official HF (e.g., DominikMacko/mdok) or Clash for GitHub? On Mac run: ssh -fNT -R 17897:127.0.0.1:12321 school"
fi
