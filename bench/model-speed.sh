#!/usr/bin/env bash
# Quick decode speed of one engine/pack pair: p01-p03 of bench/mtp-prompts, spec off then on, TMAX 16384.
# A signal for a model card, not a claim: claims need the 20-prompt median (P4).
# Read-back: the engine's own echo of tmax, spec and pack goes to OUT/readback.txt per run.
# usage: bench/model-speed.sh ENGINE PACK OUT [ENV=VAL...]
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$1; pack=$2; out=$3; shift 3
fail() { echo "FAIL $1: $2"; exit 1; }
mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 22 --timeout 900 -- env PATH=/opt/rocm/bin:/usr/bin:/bin "$0" "$eng" "$pack" "$out" "$@"
fi
export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 BARO_PACK="$pack" BARO_TMAX=16384
echo "engine=$(sha256sum "$eng" | cut -c1-16) pack=$pack env=$*" | tee "$out/arm.txt"
for spec in 0 1; do
  for p in p01 p02 p03; do
    tf=$(ls bench/mtp-prompts/$p-*.tokens)
    log=$out/$p.spec$spec.log
    env BARO_PROMPT="$tf" BARO_SPEC=$spec "$@" "$eng" > "$log" 2>&1 </dev/null || fail "$p spec$spec" "engine exit, $log"
    grep -iE 'NOT-RESIDENT' "$log" && fail "$p spec$spec" "NOT-RESIDENT"
    { echo "== $p spec$spec"; grep -iE 'tmax|spec|pack|kv' "$log" | head -4; } >> "$out/readback.txt"
    t=$(grep -m1 -oE 'tok/s_gen: [0-9.]+' "$log" | cut -d' ' -f2); [ -n "$t" ] || fail "$p spec$spec" "no tok/s_gen"
    echo "$p spec=$spec tok/s_gen $t" | tee -a "$out/summary.txt"
  done
done
echo "PASS model-speed: 6 runs"
