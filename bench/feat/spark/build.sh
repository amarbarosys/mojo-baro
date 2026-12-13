#!/usr/bin/env bash
# Build a lane spark engine: bench/feat/spark/build.sh NAME PROFILEDIR [extra mojo defines]
# Binary .work/feat/spark/out/NAME, log NAME.build.log. Run under: gpu-wait run --shared --vram 1 --mem 24 --timeout 900
set -euo pipefail
cd "$(dirname "$0")/../../.."
name=$1; prof=$2; shift 2
out=.work/feat/spark/out
mkdir -p "$out"
rm -f "$out/$name"
rc=0
./.venv/bin/mojo build serve/spark.mojo -D WMMA_TB=1 -D WMMA_C_F16=0 "$@" -I "$prof" -I . -I kernels -I serve -I tools -o "$out/$name" > "$out/$name.build.log" 2>&1 || rc=$?
if [ ! -x "$out/$name" ]; then
  echo "FAIL build: $(grep -m3 'error' "$out/$name.build.log" | cut -c1-240)"; exit 1
fi
echo "PASS build: $out/$name"
