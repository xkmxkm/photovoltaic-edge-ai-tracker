#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${APP_ROOT:-/home/xkm/photovoltaic-edge-ai-demo}"
VENV_PATH="${VENV_PATH:-$APP_ROOT/.venv}"
CONFIG_PATH="${CONFIG_PATH:-$APP_ROOT/config.k1.json}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_PATH/bin/python}"

mkdir -p "$APP_ROOT/runtime/logs"
cd "$APP_ROOT"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python virtual environment not found at $PYTHON_BIN" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" run_demo.py --config "$CONFIG_PATH"
