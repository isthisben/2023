#!/bin/bash
set -euo pipefail
mkdir -p .cache/test
clang -dynamiclib -O2 test/budget.c -o .cache/test/budget.dylib
clang -O2 test/footprint.c -o .cache/test/footprint
clang -dynamiclib -O3 -ffast-math -fblocks -framework Accelerate scripts/quant.c -o .cache/test/quant.dylib
clang -dynamiclib -O3 scripts/rans.c -o .cache/test/rans.dylib
export ZIG_GLOBAL_CACHE_DIR="$PWD/.cache/zig-global" ZIG_LOCAL_CACHE_DIR="$PWD/.cache/zig-local"
.venv/bin/python -m ziglang cc -target wasm32-freestanding -O3 -nostdlib -fno-builtin -fno-stack-protector \
  -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all scripts/rans.c -o .cache/test/rans.wasm
