#!/bin/bash
set -euo pipefail
size=$1
phase=$2
shift 2
case "$phase" in pilot|confirm) ;; *) exit 2 ;; esac
.venv/bin/python -u test/prompts.py "$phase" "$@"
node test/generation.mjs "$size" "$phase" "$@"
.venv/bin/python -u test/grade.py "$size" "$phase" "$@"
