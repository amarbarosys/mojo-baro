#!/usr/bin/env bash
# build the WMMA GEMM for gfx1100 to .work/build: usage tools/build_gemm.sh [M N K TB]; a mojo build opens the GPU
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-4096} N=${2:-4096} K=${3:-4096} TB=${4:-0} OUT=.work/build/gemm_m${1:-4096}_n${2:-4096}_k${3:-4096}_tb${4:-0}
mkdir -p "$OUT"
gpu-wait run --timeout 300 -- .venv/bin/mojo build --target-accelerator gfx1100 --emit asm -I kernels/gemm -D WMMA_C_F16=1 \
  -D WMMA_TB="$TB" -D TG_M="$M" -D TG_N="$N" -D TG_K="$K" -o "$OUT/k.s" kernels/gemm/tg_wmma_gemm.mojo >"$OUT/build.log" 2>&1 \
  || { echo "FAIL build: see $OUT/build.log"; exit 1; }
n=$(cat "$OUT"/*.amdgcn 2>/dev/null | grep -c v_wmma) || { echo "FAIL build: no v_wmma in $OUT/*.amdgcn"; exit 1; }
echo "OK $OUT/k.s ($n v_wmma)"
