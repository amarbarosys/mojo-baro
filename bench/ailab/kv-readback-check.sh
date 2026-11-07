#!/usr/bin/env bash
# usage: gpu-wait run --room cpu --cores 4 --mem 10 --timeout 300 -- bench/ailab/kv-readback-check.sh OUT
# CPU check that llama.sh --kv f32 is read back from the server's own log (K (f32) line, flash_attn line): at the default verbosity
# this build prints no llama_kv_cache line, so llama.sh passes -lv 4 with --kv; the pattern is proven on a real log before a GPU job relies on it.
# On CPU -fa is not passed (flash_attn = auto); the GPU branch passes -fa off for f32 KV and asserts 'disabled'.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "${1:?usage: kv-readback-check.sh OUT}")
[ -n "${GPU_WAITING_ROOM_JOB:-}" ] || { echo "FAIL gate: not inside a gpu-wait job (gpu-wait run --room cpu ...)"; exit 1; }
mkdir -p "$out"; export LLAMA_ENV=$out/llama.env
trap 'bench/ailab/llama.sh down > /dev/null 2>&1 || :' EXIT
rm -f "${LLAMA_ENV%.env}.kv"
bench/ailab/llama.sh up --ngl 0 --parallel 1 --port 18462 --kv f32 > "$out/up-f32.log" 2>&1 || { tail -3 "$out/up-f32.log"; echo "FAIL up-f32: see $out/up-f32.log"; exit 1; }
echo "== f32: $(cut -c1-130 "${LLAMA_ENV%.env}.arm" | sed 's/gguf=.*//')"
cut -c1-260 "${LLAMA_ENV%.env}.kv"
bench/ailab/llama.sh down > /dev/null
echo "PASS kv-readback-check"
