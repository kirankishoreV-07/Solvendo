#!/usr/bin/env bash
# Usage: ./run.sh register_a.csv register_b.csv matches.csv
# Offline. Uses numpy + rapidfuzz from the system if present, otherwise unpacks the
# bundled Linux wheels from vendor/ into .deps/ (no pip, no internet).
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: $0 register_a.csv register_b.csv matches.csv" >&2
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
VENDOR="${VENDOR:-$HERE/vendor}"
CHECK="import numpy; from rapidfuzz.process import cpdist"

if ! "$PY" -c "$CHECK" 2>/dev/null; then
  if ! PYTHONPATH="$HERE/.deps" "$PY" -c "$CHECK" 2>/dev/null; then
    "$PY" "$HERE/tools/install_deps.py" "$VENDOR" "$HERE/.deps"
  fi
  export PYTHONPATH="$HERE/.deps"
fi
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" -m reconciler.main "$1" "$2" "$3"
