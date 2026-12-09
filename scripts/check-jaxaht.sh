#!/usr/bin/env bash
# Bounded validation only: two updates per algorithm, never a full training run.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/jaxaht-env.sh"
cd "$JAXAHT_PROJECT_ROOT"
JAXAHT_CHECK_RUN="${1:-outputs/jaxaht_check_$(date -u +%Y%m%dT%H%M%SZ)}"
JAXAHT_PYTHON="$JAXAHT_PROJECT_ROOT/envs/jaxaht/bin/python"
test ! -e "$JAXAHT_CHECK_RUN" || { echo "Choose a new output directory: $JAXAHT_CHECK_RUN" >&2; exit 1; }
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/plan" --stage plan
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/probe" --stage probe --expected-peak-mib 3072
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/brdiv" --stage brdiv --updates 2
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/trajedi" --stage trajedi --updates 2
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/ego-brdiv" --stage ego-brdiv --updates 2 \
  --brdiv-source "$JAXAHT_CHECK_RUN/brdiv"
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/ego-trajedi" --stage ego-trajedi --updates 2 \
  --trajedi-source "$JAXAHT_CHECK_RUN/trajedi"
"$JAXAHT_PYTHON" -B scripts/run_jaxaht.py "$JAXAHT_CHECK_RUN/ego-union" --stage ego-union --updates 2 \
  --brdiv-source "$JAXAHT_CHECK_RUN/brdiv" --trajedi-source "$JAXAHT_CHECK_RUN/trajedi"
