#!/usr/bin/env bash
# Build the qwen35 engine for Qwen3.5-4B from a patched copy of serve/ (the
# build-variant.sh comptime NAME=VALUE idiom, on a copy so the tree is never
# touched): in-tree defines for H/FFN changed the 9B kernels' codegen (binary sha
# differs), so the 4B shape lives only in the copy.
# 4B vs 9B: H 2560, FFN 9216, base rope (no YaRN x4); layers, heads, SSM dims,
# vocab and tokenizer are the same. MEGA_ALLOWED stays True: False is the engine's
# MoE switch (engine.mojo comptime if not MEGA_ALLOWED), so the megakernel is
# turned off at run time with BARO_MEGA=0 where its 4B shape is not gated.
# usage: bench/build-q35-4b.sh OUT_BIN [mojo build flags, e.g. -D BARO_SEQ_CAP=1]
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?usage: bench/build-q35-4b.sh OUT_BIN [mojo flags]}")
shift
src=.work/q35-4b-src
fail() { echo "FAIL $1: $2"; exit 1; }

rm -rf "$src" && mkdir -p "$src/serve"
cp serve/*.mojo "$src/serve/"
m=$src/serve/model_qwen35.mojo
for kv in H=2560 FFN=9216 "FREQ_SCALE=Float32(1.0)" "MSCALE=Float32(1.0)"; do
  name=${kv%%=*}
  grep -qE "^comptime $name = " "$m" || fail patch "no comptime $name in $m"
  sed -i -E "s/^comptime $name = .*\$/comptime $name = ${kv#*=}/" "$m"
done
./.venv/bin/mojo build "$src/serve/engine.mojo" -I . -I kernels "$@" -o "$out" > "$out.build.log" 2>&1 \
  || fail build "$(grep -m1 'error:' "$out.build.log") ($out.build.log)"
echo "built $out sha=$(sha256sum "$out" | cut -c1-16)"
