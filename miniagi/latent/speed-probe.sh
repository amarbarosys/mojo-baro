#!/usr/bin/env bash
# speed-probe.sh OUTDIR [B...]: step time of the latent trainer at the default (1.59M) and 63M (D1024 H16 L5)
# builds, text arm (default layout: S=44 rows; the run prints S and supervised rows), per LACT profile (PROFILES, default current then Ultimate-AI; the current one is restored on exit).
# ms/step = the run's own STEADY line (warm=20: updates 21..70 in one process). Subtracting two runs (20 and 70
# updates) multiplied the short run's start-up jitter by 20: 132-167 ms for a 134 ms step.
# Run INSIDE one gpu-wait job (the card alone: a shared card read 10.4 vs 8.0 ms/step).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUTDIR}; shift; BS=${*:-256}
W=$(cd "$(dirname "$0")/../.." && pwd)/.work
mkdir -p "$O"
cur=$(lact cli profile get 2>/dev/null | tail -1 || true)
[ -n "$cur" ] && trap 'lact cli profile set "$cur" >/dev/null 2>&1 || true' EXIT
steady() { "$1" text 70 "$2" 1 - 64 lr=3e-4 warm=20 2>&1 | tee -a "$O/raw.log" | awk '/^STEADY/{print $3}'; }
for prof in ${PROFILES:-${cur:-current} Ultimate-AI}; do  # PROFILES="A B": LACT profiles to sweep
  [ "$prof" != "${cur:-current}" ] && { lact cli profile set "$prof" >/dev/null || fail profile "$prof"; sleep 5; }
  for bin in ${BINS:-run run64}; do
    for b in $BS; do
      ms=$(steady "$W/$bin" "$b")
      [ -n "$ms" ] || fail run "$bin b=$b (see $O/raw.log)"
      np=$(grep -oE ' np [0-9]+' "$O/raw.log" | tail -1 | awk '{print $2}')
      S=$(grep '^RESULT' "$O/raw.log" | tail -1 | awk '{for(i=1;i<NF;i++) if($i=="S") print $(i+1)}')
      [ -n "$S" ] || fail shape "no S in RESULT (old binary?)"
      # 6N MFU proxy (approximate: 6 * NP FLOPs per processed row, attention FLOPs not counted) vs 123 TFLOPS bf16 WMMA
      awk -v ms="$ms" -v np="$np" -v b="$b" -v S="$S" -v p="$prof" -v n="$bin" 'BEGIN{t=6*np*b*S/(ms/1000);
        printf "%s %s np=%d b=%d S=%d ms/step %.2f rows/s %.0f TFLOPS(6N) %.1f MFU(6N) %.1f%%\n", p, n, np, b, S, ms, b*S/(ms/1000), t/1e12, 100*t/123e12}' | tee -a "$O/rows.txt"
    done
  done
done
