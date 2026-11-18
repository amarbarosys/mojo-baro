#!/usr/bin/env bash
# speed-probe.sh OUTDIR [B...]: step time of the latent trainer at the default (1.59M) and 63M (D1024 H16 L5)
# builds, text arm S=41, per LACT profile (PROFILES, default current then Ultimate-AI; the current one is restored on exit).
# ms/step = (train_sec(70 steps) - train_sec(20 steps)) / 50, so JIT and first-touch cost cancel.
# Run INSIDE one gpu-wait job (the card alone: a shared card read 10.4 vs 8.0 ms/step).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUTDIR}; shift; BS=${*:-256}
W=$(cd "$(dirname "$0")/../.." && pwd)/.work
mkdir -p "$O"
cur=$(lact cli profile get 2>/dev/null | tail -1 || true)
[ -n "$cur" ] && trap 'lact cli profile set "$cur" >/dev/null 2>&1 || true' EXIT
sec() { "$1" text "$2" "$3" 1 - 64 lr=3e-4 2>&1 | tee -a "$O/raw.log" | awk '/^RESULT/{for(i=1;i<=NF;i++) if($i=="train_sec") print $(i+1)}'; }
for prof in ${PROFILES:-${cur:-current} Ultimate-AI}; do  # PROFILES="A B": LACT profiles to sweep
  [ "$prof" != "${cur:-current}" ] && { lact cli profile set "$prof" >/dev/null || fail profile "$prof"; sleep 5; }
  for bin in ${BINS:-run run64}; do
    for b in $BS; do
      a=$(sec "$W/$bin" 20 "$b"); z=$(sec "$W/$bin" 70 "$b")
      [ -n "$a" ] && [ -n "$z" ] || fail run "$bin b=$b (see $O/raw.log)"
      np=$(grep -oE ' np [0-9]+' "$O/raw.log" | tail -1 | awk '{print $2}')
      # MFU vs 123 TFLOPS bf16 WMMA peak: 6 * NP * b * 41 tokens per step
      awk -v a="$a" -v z="$z" -v np="$np" -v b="$b" -v p="$prof" -v n="$bin" 'BEGIN{ms=(z-a)*1000/50; t=6*np*b*41/(ms/1000);
        printf "%s %s np=%d b=%d ms/step %.2f tok/s %.0f TFLOPS %.1f MFU %.1f%%\n", p, n, np, b, ms, b*41/(ms/1000), t/1e12, 100*t/123e12}' | tee -a "$O/rows.txt"
    done
  done
done
