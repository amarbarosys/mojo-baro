#!/usr/bin/env bash
# Does spark's batched prefill slow the decode that follows? One spark binary, BARO_PREFILL_ROWS=0 vs 1 interleaved per
# prompt, at BARO_GEN 64 and 256 (a clock-ramp cause shrinks at 256, a kernel cause does not). Reads back per run: tmax
# from the engine, prefill_s (rows=1 must be the fast path), generated ids (equal across arms).
# usage: tools/prefill_decode_ab.sh SPARK PACK OUTDIR
set -euo pipefail
cd "$(dirname "$0")/.."
spark=$1 pack=$2 out=$3
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --timeout 900 -- "$0" "$@"
fi
mkdir -p "$out"
echo "spark=$spark sha=$(sha256sum "$spark" | cut -c1-16) pack=$pack load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee "$out/arm.txt"
: > "$out/runs.txt"
for f in tests/prompts/*.ids; do
  p=$(basename "$f" .ids)
  tr ',' ' ' < "$f" > "$out/$p.tokens"
  for g in 64 256; do for r in 0 1; do
    log=$(env BARO_PREFILL_ROWS=$r BARO_GEN=$g BARO_PROMPT="$out/$p.tokens" BARO_PACK="$pack" BARO_SPEC=0 BARO_MEGA=0 "$spark" 2>&1) \
      || { echo "FAIL run $p r$r g$g: engine exit"; echo "$log" | tail -3; exit 1; }
    echo "$log" > "$out/$p.g$g.r$r.log"
    pf=$(echo "$log" | grep -oP 'prefill_s: \K[0-9.e-]+' || true)
    ts=$(echo "$log" | grep -oP 'tok/s_gen: \K[0-9.]+' || true)
    ids=$(echo "$log" | grep -oP '^generated: \K.*' | md5sum | cut -c1-8)
    [ -n "$ts" ] && [ -n "$pf" ] || { echo "FAIL run $p r$r g$g: no tok/s_gen or prefill_s"; exit 1; }
    echo "$p g$g r$r tok_s $ts prefill_s $pf ids $ids" | tee -a "$out/runs.txt"
  done; done
done
python3 - "$out/runs.txt" <<'PY'
import sys, statistics as st
rows = [l.split() for l in open(sys.argv[1])]
for g in ("g64", "g256"):
    a = {r[0]: r for r in rows if r[1] == g and r[2] == "r0"}
    b = {r[0]: r for r in rows if r[1] == g and r[2] == "r1"}
    ratio = [float(b[k][4]) / float(a[k][4]) for k in a]
    same = sum(a[k][8] == b[k][8] for k in a)
    print(f"{g}: rows0 median {st.median(float(r[4]) for r in a.values()):.1f} tok/s, rows1 {st.median(float(r[4]) for r in b.values()):.1f}, "
          f"rows1/rows0 median {st.median(ratio):.4f} (min {min(ratio):.4f}, max {max(ratio):.4f}), ids same {same}/{len(a)}, "
          f"prefill_s median r0 {st.median(float(r[6]) for r in a.values()):.4f} r1 {st.median(float(r[6]) for r in b.values()):.4f}")
PY
