# Source before installing or checking the GPU environment prepared for HSP.
HSP_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export HSP_PROJECT_ROOT FASTAP_ROOT="$HSP_PROJECT_ROOT"
export HSP_CHECKOUT="$HSP_PROJECT_ROOT/third_party/HSP"
export TMPDIR="$HSP_PROJECT_ROOT/.tmp/hsp" TMP="$HSP_PROJECT_ROOT/.tmp/hsp" TEMP="$HSP_PROJECT_ROOT/.tmp/hsp"
export XDG_CACHE_HOME="$HSP_PROJECT_ROOT/.cache/hsp" XDG_DATA_HOME="$HSP_PROJECT_ROOT/.cache/hsp/data"
export XDG_CONFIG_HOME="$HSP_PROJECT_ROOT/.cache/hsp/config" XDG_STATE_HOME="$HSP_PROJECT_ROOT/.cache/hsp/state"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
# Reuse the already populated project-local wheel cache; no system cache is used.
export UV_CACHE_DIR="$HSP_PROJECT_ROOT/.cache/jaxaht/uv" UV_PYTHON_INSTALL_DIR="$HSP_PROJECT_ROOT/envs/python"
export UV_PYTHON_BIN_DIR="$XDG_CACHE_HOME/bin" PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax" JAX_ENABLE_COMPILATION_CACHE=true
export WANDB_MODE=disabled WANDB_DIR="$HSP_PROJECT_ROOT/outputs/hsp-wandb"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$UV_PYTHON_BIN_DIR" "$JAX_COMPILATION_CACHE_DIR" "$WANDB_DIR"
# Only the monitored launcher binds the physical GPU UUID and allocator limit.
