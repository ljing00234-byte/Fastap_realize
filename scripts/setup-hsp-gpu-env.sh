#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/hsp-env.sh"
cd "$HSP_PROJECT_ROOT"
HSP_PINNED_COMMIT=79be728dafaa6217cc15d285525bb4dc149bdeda
HSP_UV="$HSP_PROJECT_ROOT/.cache/epymarl/bootstrap/bin/uv"
test -x "$HSP_UV" || { echo "Project-local uv is missing: $HSP_UV" >&2; exit 1; }
df -h "$HSP_PROJECT_ROOT"
if [ ! -d "$HSP_CHECKOUT" ]; then
  git -c credential.helper= clone --no-checkout --depth 1 https://github.com/samjia2000/HSP.git "$HSP_CHECKOUT"
  git -C "$HSP_CHECKOUT" fetch --depth 1 origin "$HSP_PINNED_COMMIT"
  git -C "$HSP_CHECKOUT" checkout --detach "$HSP_PINNED_COMMIT"
fi
test "$(git -C "$HSP_CHECKOUT" remote get-url origin)" = https://github.com/samjia2000/HSP.git
test "$(git -C "$HSP_CHECKOUT" rev-parse HEAD)" = "$HSP_PINNED_COMMIT"
git -C "$HSP_CHECKOUT" diff --exit-code HEAD --
"$HSP_UV" python install 3.11.13
if [ ! -x "$HSP_PROJECT_ROOT/envs/hsp-gpu/bin/python" ]; then
  "$HSP_UV" venv --python 3.11.13 "$HSP_PROJECT_ROOT/envs/hsp-gpu"
fi
"$HSP_PROJECT_ROOT/envs/hsp-gpu/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 11, 13)'
"$HSP_UV" pip install --python "$HSP_PROJECT_ROOT/envs/hsp-gpu/bin/python" -r requirements-hsp-gpu-env-lock.txt
"$HSP_UV" pip check --python "$HSP_PROJECT_ROOT/envs/hsp-gpu/bin/python"
# This installs JaxMARL's GPU game engine. It does not install the author's
# CPU HSP trainer, implement HSP in JAX, or allocate a GPU during setup.
