#!/usr/bin/env bash
# mojo build with wavegroup's kernels and mojo-baro's kernels on the include path (imported, never copied); opens the GPU
set -euo pipefail
cd "$(dirname "$0")/.."
B=${BARO:-$HOME/Projects/mojo/mojo-baro}
[ -d "$B/kernels" ] || { echo "FAIL mojo.sh: no mojo-baro at $B (set BARO)"; exit 1; }
exec gpu-wait run --timeout 380 -- .venv/bin/mojo build -I kernels/gemm -I kernels/gemv -I kernels/llama -I "$B/kernels" -I "$B" -I "$B/serve" -I "$B/tools" "$@"
