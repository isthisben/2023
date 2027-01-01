#!/bin/bash
set -euo pipefail
.venv/bin/python -u scripts/release.py
.venv/bin/python -u scripts/check_package.py "$@"
.venv/bin/python -u test/package_controls.py
.venv/bin/python -u scripts/inline_chart.py
