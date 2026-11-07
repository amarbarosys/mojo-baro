#!/usr/bin/env bash
# usage: bench/ailab/serve-cycles.sh OUTDIR       P3 GPU check: up -> 20 asks -> down, CYCLES (3) times, one gpu-wait job
# Each cycle: serve.sh up (QUEUE=none inside this job; arm read back from the running engine), one lockstep step of N (20)
# bodies through the runner's own ask_openai (bench/ailab/step.py, P0 bodies), serve.sh down (engine child gone, VRAM within
# 100 MB of the idle before `up`). PASS = every cycle: 0 errors / 429 / 4xx / 5xx, down ok, and the VRAM after each down within
# 100 MB of the idle before the first up.
# Env: CYCLES (3) N (20) ENGINE PACK TMAX (24576) KV_POOL (3) VRAM_GB (20) TIMEOUT (900) STEP_STUB=1 (CPU dry run, no queue)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 1 ] || { echo "FAIL usage: serve-cycles.sh OUTDIR"; exit 1; }
out=$1
case $out in /*) echo "FAIL args: OUTDIR must be relative to the repo root"; exit 1 ;; esac
cycles=${CYCLES:-3}; n=${N:-20}; tmax=${TMAX:-24576}; kvp=${KV_POOL:-3}
engine=${ENGINE:-.work/ailab/engine-seqs32s2}; pack=${PACK:-.work/ailab/pack-kq}
GW=${GW:-$HOME/.local/bin/gpu-wait}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ] && [ -z "${STEP_STUB:-}" ]; then
  mkdir -p "$out"
  exec "$GW" run --timeout "${TIMEOUT:-900}" --vram "${VRAM_GB:-20}" --label ailab-cycles -- env CYCLES="$cycles" N="$n" TMAX="$tmax" \
    KV_POOL="$kvp" ENGINE="$engine" PACK="$pack" "$PWD/$0" "$out"
fi
mkdir -p "$out"
if [ -n "${STEP_STUB:-}" ]; then
  export STUB_VRAM=${STUB_VRAM:-1200000000} FAKE_OUT=$PWD/$out/stub-req.jsonl STUB_CACHED=${STUB_CACHED:-3569}; engine=bench/stub-engine.py; : > "$FAKE_OUT"
fi
vram() { if [ -n "${STUB_VRAM:-}" ]; then echo "$STUB_VRAM"; else cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1; fi; }
idle0=$(vram); fails=0; up=""
trap 'if [ -n "$up" ]; then bench/ailab/serve.sh down DIR="$up" > /dev/null 2>&1 || :; fi' EXIT
echo "cycles: commit=$(git rev-parse --short HEAD) n=$n cycles=$cycles tmax=$tmax kv_pool=$kvp engine=$engine sha=$(sha256sum "$engine" | cut -c1-16) vram_idle_mib=$(( idle0 / 1048576 ))" | tee "$out/arm.txt"
for c in $(seq "$cycles"); do
  d=$out/cycle$c; mkdir -p "$d"; up=$d
  bench/ailab/serve.sh up QUEUE=none DIR="$d" ENGINE="$engine" PACK="$pack" N="$n" KV_POOL="$kvp" TMAX="$tmax" PORT=$(( 18800 + c )) \
    EXTRA="${FAKE_OUT:+FAKE_OUT=$FAKE_OUT}" > "$d/up.log" 2>&1 || { tail -3 "$d/up.log"; echo "FAIL cycle$c: serve.sh up, see $d/up.log"; exit 1; }
  url=$(sed -n 's/^URL=//p' "$d/serve.env")
  python3 -I bench/ailab/step.py "$url" "$n" 1 "$d/run" > "$d/step.log" 2>&1 || { tail -3 "$d/step.log"; echo "FAIL cycle$c: step.py"; exit 1; }
  sum=$(tail -1 "$d/step.log")
  bench/ailab/serve.sh down DIR="$d" > "$d/down.log" 2>&1 || { cat "$d/down.log"; echo "FAIL cycle$c: serve.sh down"; exit 1; }
  up=""
  now=$(vram)
  bad=$(( $(sed -n 's/.*\berrors=\([0-9]*\).*/\1/p' <<<"$sum") + $(sed -n 's/.*http429=\([0-9]*\).*/\1/p' <<<"$sum") + $(sed -n 's/.*http5xx=\([0-9]*\).*/\1/p' <<<"$sum") + $(sed -n 's/.*http4xx=\([0-9]*\).*/\1/p' <<<"$sum") ))
  echo "cycle $c: $sum | $(cat "$d/down.log") | vram_after_mib=$(( now / 1048576 ))" | tee -a "$out/arm.txt"
  if [ "$bad" -ne 0 ]; then echo "FAIL cycle$c: $bad error/429/4xx/5xx"; fails=$((fails + 1)); fi
  if [ $(( now - idle0 )) -gt 104857600 ]; then echo "FAIL cycle$c: VRAM $(( now / 1048576 )) MiB vs idle $(( idle0 / 1048576 )) MiB"; fails=$((fails + 1)); fi
done
[ "$fails" -eq 0 ] || { echo "FAIL serve-cycles: $fails problem(s)"; exit 1; }
echo "PASS serve-cycles: $cycles x (up, $n asks, down), VRAM back to idle each time"
