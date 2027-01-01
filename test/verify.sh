#!/bin/bash
set -euo pipefail
case "${1:-}" in
  4B|9B) model=$1 ;;
  *) exit 2 ;;
esac
.venv/bin/python -u scripts/quality.py "$model"
node test/roundtrip.mjs "$model"
node test/parity.mjs "$model"
