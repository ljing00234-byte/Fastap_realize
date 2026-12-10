# Source before running the independent LBF adapter in the existing JAX environment.
# This script does not install dependencies, initialize CUDA, or bind a GPU.
LBF_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$LBF_PROJECT_ROOT/scripts/jaxaht-env.sh"
export LBF_PROJECT_ROOT FASTAP_ROOT="$LBF_PROJECT_ROOT"
export LBF_PYTHON="$LBF_PROJECT_ROOT/envs/jaxaht/bin/python"
export TMPDIR="$LBF_PROJECT_ROOT/.tmp/lbf" TMP="$LBF_PROJECT_ROOT/.tmp/lbf" TEMP="$LBF_PROJECT_ROOT/.tmp/lbf"
export XDG_CACHE_HOME="$LBF_PROJECT_ROOT/.cache/lbf" XDG_DATA_HOME="$LBF_PROJECT_ROOT/.cache/lbf/data"
export XDG_CONFIG_HOME="$LBF_PROJECT_ROOT/.cache/lbf/config" XDG_STATE_HOME="$LBF_PROJECT_ROOT/.cache/lbf/state"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" UV_PYTHON_INSTALL_DIR="$LBF_PROJECT_ROOT/envs/python"
export UV_PYTHON_BIN_DIR="$XDG_CACHE_HOME/bin" PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax" JAX_ENABLE_COMPILATION_CACHE=true
export WANDB_MODE=disabled WANDB_DIR="$LBF_PROJECT_ROOT/outputs/lbf-wandb"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
# The GPU 2 monitor supplies the verified physical-device UUID and allocator limit.
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$UV_PYTHON_BIN_DIR" "$JAX_COMPILATION_CACHE_DIR" "$WANDB_DIR"
