#!/usr/bin/env bash
# CPU check of tools/flash-slim.mojo against tools/flash-slim-oracle.py: keep set byte-identical on a synthetic trace,
# score argmax equal and KL within 1e-3 relative on 6 rows of random hidden states against Flash's real output.weight.
# usage: tools/flash-slim-check.sh [BIN]   (BIN default .work/flash-slim/flash-slim, built if missing)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
BIN=${1:-.work/flash-slim/flash-slim}
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
PY="env PYTHONPATH=$HOME/Projects/imports/llama.cpp/gguf-py ./.venv/bin/python3"
W=.work/flash-slim/check
mkdir -p "$W"
[ -x "$BIN" ] || ./.venv/bin/mojo build tools/flash-slim.mojo -I serve -I tools -o "$BIN" || { echo "FAIL build: tools/flash-slim.mojo"; exit 1; }
$PY tools/flash-slim-oracle.py mkcase "$W" 16 3
mkdir -p "$W/m2"; $PY tools/flash-slim-oracle.py mkcase "$W/m2" 16 3 8; cp "$W/m2/trace.txt" "$W/trace2.txt"
"$BIN" keep "$W/trace.txt" 16 0.95 "$W/keep.txt" a,b,c a,b > "$W/keep.log" || { echo "FAIL keep: see $W/keep.log"; exit 1; }
$PY tools/flash-slim-oracle.py keep "$W/trace.txt" 16 0.95 a,b,c a,b > "$W/keep.oracle"
grep -v '^#' "$W/keep.txt" | cmp -s - "$W/keep.oracle" || { echo "FAIL keep: $W/keep.txt differs from $W/keep.oracle"; exit 1; }
echo "ok   keep set identical to the oracle ($(wc -l < "$W/keep.oracle") lines); $(grep KILL-LINE "$W/keep.log")"
"$BIN" keep "$W/trace.txt,$W/trace2.txt" 16 v0.9 "$W/keepv.txt" a,b,a a > "$W/keepv.log" || { echo "FAIL keep calibrated: see $W/keepv.log"; exit 1; }
$PY tools/flash-slim-oracle.py keep "$W/trace.txt,$W/trace2.txt" 16 v0.9 a,b,a a > "$W/keepv.oracle"
grep -v '^#' "$W/keepv.txt" | cmp -s - "$W/keepv.oracle" || { echo "FAIL keep calibrated: $W/keepv.txt differs from $W/keepv.oracle"; exit 1; }
echo "ok   calibrated two-trace keep set identical to the oracle ($(wc -l < "$W/keepv.oracle") lines); $(grep KILL-LINE "$W/keepv.log" | cut -d' ' -f1-12)"
"$BIN" coact "$W/trace.txt" 5 "$W/l5.edges" > /dev/null && graph-shard "$W/l5.edges" 3 --parts "$W/l5.parts" > "$W/shard.log" 2>&1 \
  || { echo "FAIL coact/graph-shard: see $W/shard.log"; exit 1; }
"$BIN" groups "$W/trace.txt" 16 a,b,c 5 "$W/l5.parts" > "$W/groups.log" || { echo "FAIL groups: see $W/groups.log"; exit 1; }
$PY tools/flash-slim-oracle.py groups "$W/trace.txt" 16 3 5 "$W/l5.parts" > "$W/groups.oracle"
$PY - "$W/groups.log" "$W/groups.oracle" <<'PY'
import sys
g = open(sys.argv[1]).readline().split(); o = open(sys.argv[2]).readline().split()
mi, oi = (float(g[g.index("intra") + 1]), float(g[g.index("mi_bits") + 1])), (float(o[1]), float(o[2]))
if any(abs(a - b) > 1e-9 for a, b in zip(mi, oi)):
    sys.exit(f"FAIL groups: mojo {mi} oracle {oi}")
print(f"ok   groups intra {mi[0]:.6f} and MI {mi[1]:.6f} bits equal the oracle (graph-shard k=3 on layer 5)")
PY
for l in $(seq 0 47); do "$BIN" coact "$W/trace.txt" $l "$W/g$l.edges" > /dev/null && graph-shard "$W/g$l.edges" 4 --parts "$W/g$l.k4.parts" > /dev/null 2>&1 \
  || { echo "FAIL gkeep fixture: layer $l"; exit 1; }; done
"$BIN" gkeep "$W/g" 4 "$W/trace.txt,$W/trace2.txt" 16 0.9 "$W/gkeep.txt" a,b,a a > "$W/gkeep.log" || { echo "FAIL gkeep: see $W/gkeep.log"; exit 1; }
$PY tools/flash-slim-oracle.py gkeep "$W/g" 4 "$W/trace.txt,$W/trace2.txt" 16 0.9 a,b,a a > "$W/gkeep.oracle"
grep -v '^#' "$W/gkeep.txt" | cmp -s - "$W/gkeep.oracle" || { echo "FAIL gkeep: $W/gkeep.txt differs from $W/gkeep.oracle"; exit 1; }
echo "ok   group keep set identical to the oracle ($(wc -l < "$W/gkeep.oracle") lines)"
/usr/bin/time -f "mojo score %e s %M KB" "$BIN" score "$GGUF" "$W/ref.f32" "$W/arm.f32" 16 a,b,c a,b 6 "$W/ids.txt" > "$W/score.log" 2> "$W/score.time" \
  || { echo "FAIL score: see $W/score.log"; exit 1; }
/usr/bin/time -f "oracle score %e s %M KB" $PY tools/flash-slim-oracle.py score "$GGUF" "$W/ref.f32" "$W/arm.f32" 6 16 "$W/ids.txt" > "$W/score.oracle" 2> "$W/oracle.time"
$PY - "$W/score.log" "$W/score.oracle" <<'PY'
import sys
def rows(p):
    return {l.split()[1]: l.split() for l in open(p) if l.startswith("row ")}
a, b = rows(sys.argv[1]), rows(sys.argv[2])
bad = []
for k, r in b.items():
    m = a.get(k)
    if m is None or m[3] != r[3] or m[5] != r[5] or any(abs(float(m[i]) - float(r[i])) > 1e-3 * max(abs(float(r[i])), 1e-6) for i in (7, 9, 11)):
        bad.append(k)
if bad or len(b) != 6:
    sys.exit(f"FAIL score rows {bad} (have {len(b)} oracle rows)")
print("ok   score argmax equal, KL and next-token NLL within 1e-3 rel on 6 rows; KL oracle/mojo:", " ".join(f"{float(b[k][7]):.4g}/{float(a[k][7]):.4g}" for k in sorted(b)))
PY
cat "$W/score.time" "$W/oracle.time"
echo "PASS flash-slim-check 5/5"
