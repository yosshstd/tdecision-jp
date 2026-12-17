#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export OPENBLAS_NUM_THREADS="${JP_THREADS:-4}"
export OMP_NUM_THREADS="${JP_THREADS:-4}"
if [[ ! -f "$here/build/libjp.so" || ! -x "$here/.venv/bin/python" ]]; then
    bash "$here/setup.sh"
fi
exec "$here/.venv/bin/python" -u "$here/jp.py" "$@"
