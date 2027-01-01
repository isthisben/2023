#!/bin/bash
set -euo pipefail
case "${1:-}" in
  4B|9B) model=$1 ;;
  *) exit 2 ;;
esac
.venv/bin/python -u scripts/quantize.py "$model"
.venv/bin/python -u scripts/pack.py "$model"
.venv/bin/python scripts/wasm.py "$model"
.venv/bin/python scripts/build.py "$model"
