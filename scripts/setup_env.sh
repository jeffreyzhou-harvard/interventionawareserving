#!/usr/bin/env bash
# Create a virtualenv and install the engine fork (GPU box) or just the analysis package (laptop).
#
#   scripts/setup_env.sh            # GPU machine: engine + iaserve + dev extras
#   scripts/setup_env.sh --cpu-only # laptop: iaserve + pytest + CPU torch (unit tests only)
#
# The engine pins torch==2.8.0, sgl-kernel==0.3.8 and flashinfer_python==0.3.0 (CUDA 12.x).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
VENV=${VENV:-.venv}
CPU_ONLY=0
[[ "${1:-}" == "--cpu-only" ]] && CPU_ONLY=1

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV" --python "$PY"
  PIP="uv pip install --python $VENV/bin/python"
else
  "$PY" -m venv "$VENV"
  PIP="$VENV/bin/python -m pip install"
  $PIP --upgrade pip
fi

if [[ $CPU_ONLY -eq 0 ]]; then
  $PIP -e "engine/kvflow/python[all]"
  $PIP -e ".[analysis,dev]"
else
  $PIP -e ".[dev]"
fi

echo "done. activate with: source $VENV/bin/activate"
echo "run the unit tests with: $VENV/bin/python -m pytest"
