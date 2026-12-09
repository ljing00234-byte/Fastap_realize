#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/jaxaht-env.sh"
cd "$JAXAHT_PROJECT_ROOT"
JAXAHT_PINNED_COMMIT=87a9e44b9b4c24167905b462f7bf0e3fc554346b
JAXAHT_UV="$JAXAHT_PROJECT_ROOT/.cache/epymarl/bootstrap/bin/uv"
test -x "$JAXAHT_UV" || { echo "Project-local uv is missing: $JAXAHT_UV" >&2; exit 1; }
df -h "$JAXAHT_PROJECT_ROOT"
if [ ! -d "$JAXAHT_CHECKOUT" ]; then
  git clone --no-checkout --depth 1 https://github.com/LARG/jax-aht.git "$JAXAHT_CHECKOUT"
  git -C "$JAXAHT_CHECKOUT" fetch --depth 1 origin "$JAXAHT_PINNED_COMMIT"
  git -C "$JAXAHT_CHECKOUT" checkout --detach "$JAXAHT_PINNED_COMMIT"
fi
test "$(git -C "$JAXAHT_CHECKOUT" remote get-url origin)" = https://github.com/LARG/jax-aht.git
test "$(git -C "$JAXAHT_CHECKOUT" rev-parse HEAD)" = "$JAXAHT_PINNED_COMMIT"
git -C "$JAXAHT_CHECKOUT" diff --exit-code HEAD --
"$JAXAHT_UV" python install 3.11.13
if [ ! -x "$JAXAHT_PROJECT_ROOT/envs/jaxaht/bin/python" ]; then
  "$JAXAHT_UV" venv --python 3.11.13 "$JAXAHT_PROJECT_ROOT/envs/jaxaht"
fi
"$JAXAHT_PROJECT_ROOT/envs/jaxaht/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11)'
"$JAXAHT_UV" pip install --python "$JAXAHT_PROJECT_ROOT/envs/jaxaht/bin/python" -r requirements-jaxaht-lock.txt
"$JAXAHT_UV" pip check --python "$JAXAHT_PROJECT_ROOT/envs/jaxaht/bin/python"
# No GPU allocation or 20 GB all-algorithm smoke test is started by installation.
