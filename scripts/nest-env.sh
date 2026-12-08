# Source from Bash before installing or running the NEST motivation experiments.
NEST_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export NEST_ROOT FASTAP_ROOT="$NEST_ROOT"
export TMPDIR="$NEST_ROOT/.tmp/nest" TMP="$NEST_ROOT/.tmp/nest" TEMP="$NEST_ROOT/.tmp/nest"
export XDG_CACHE_HOME="$NEST_ROOT/.cache/nest" XDG_DATA_HOME="$NEST_ROOT/.cache/nest/data"
export XDG_CONFIG_HOME="$NEST_ROOT/.cache/nest/config" XDG_STATE_HOME="$NEST_ROOT/.cache/nest/state"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" UV_PYTHON_INSTALL_DIR="$NEST_ROOT/envs/python"
export UV_PYTHON_BIN_DIR="$XDG_CACHE_HOME/bin" PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax" JAX_ENABLE_COMPILATION_CACHE=true
export WANDB_MODE=disabled WANDB_DIR="$NEST_ROOT/outputs/nest-wandb"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# The monitored launcher sets the CUDA UUID and a fraction derived from its reservation.
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$UV_PYTHON_BIN_DIR" "$JAX_COMPILATION_CACHE_DIR"
