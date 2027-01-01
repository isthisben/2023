#!/bin/bash
# Finish controls in sequence. Do not mix or replace an earlier official run.
set -euo pipefail
for size in 4B 9B; do
    test ! -e "results/$size/protocol-lock.json"
    node test/replay.mjs "$size"
done
.venv/bin/python -u test/wasi.py
.venv/bin/python -u test/metrics.py
.venv/bin/python -u test/control.py
node test/resume.mjs
for size in 4B 9B; do
    .venv/bin/python -u test/freeze.py "$size" --create
done
