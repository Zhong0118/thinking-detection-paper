# Source from bash on school before downloads, generation or scoring.
source /data/zhongxu/thinking-detection-paper/env.sh --mirror
export XDG_CACHE_HOME="$BASE_DIR/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export VLLM_CONFIG_ROOT="$BASE_DIR/envs/vllm-config"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=4
P01_ENV="$BASE_DIR/envs/p01"
RUN="$BASE_DIR/runs/P01"
mkdir -p "$XDG_CACHE_HOME" "$RUN/report" "$BASE_DIR/logs"
