#!/usr/bin/env bash
# Flash-slim round 1 (bench/flash-slim-protocol.md): one gpu-wait job, four q4x processes on the same binary.
#   T trace      trace batch (8 x 1024), Q4X_EXPERTS          -> keep set (tools/flash-slim keep, CPU, in the job)
#   R reference  eval batch (8 x 256), Q4X_HIDDEN_F32
#   I identity   eval batch, Q4X_KEEP = all 512 experts       -> must equal R byte for byte
#   M masked     eval batch, Q4X_KEEP = keep set
# then, after the job, tools/flash-slim score R vs M on the CPU. Every arm's parameters are read back from its log
# (sequences, tokens, keep count, hidden row count) into OUT/receipt.txt (P1); any mismatch is a FAIL.
# usage: bench/flash-slim.sh OUT_DIR [COVER[,COVER...]]   (inputs: bench/flash-slim-prompts.sh .work/flash-slim/prompts)
# FLASH_SLIM_REUSE=RUN_DIR reuses that run's trace and reference hidden rows (same binary sha, read back) and runs
# only the masked arms, one per COVER (M-<cover>), each scored against the reused reference.
# FLASH_SLIM_TRACES="a.ids b.ids ..." (with FLASH_SLIM_TRACE_SEQ and FLASH_SLIM_TRACE_CATS, the per-sequence category
# list of every batch) runs one trace arm per batch (T1..Tn) instead of reusing or running the round 1 trace.
# A COVER of vC is the calibrated per-layer keep size (tools/flash-slim keep); gC keeps whole co-activation groups
# (tools/flash-slim gkeep, parts FLASH_SLIM_GROUPS<layer>.k<FLASH_SLIM_GROUP_K>.parts). FLASH_SLIM_TRACE_FILES=a,b,..
# uses finished Q4X_EXPERTS traces (with FLASH_SLIM_TRACE_SEQ / _CATS) instead of running trace arms.
set -euo pipefail
OUT=${1:?out dir}; COVER=${2:-0.95}
REPO=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
BIN=${Q4X_BIN:-.work/flash-slim/q4x}
TOOL=${FLASH_SLIM_TOOL:-.work/flash-slim/flash-slim}
PD=${FLASH_SLIM_PROMPTS:-.work/flash-slim/prompts}
CATS=skills,papers,notes,mojo,python,math,prose,docs; IN=skills,papers
TRS=${FLASH_SLIM_TRACES:-}; TFS=${FLASH_SLIM_TRACE_FILES:-}; GP=${FLASH_SLIM_GROUPS:-}; GK=${FLASH_SLIM_GROUP_K:-16}; TSEQ=${FLASH_SLIM_TRACE_SEQ:-1024}; TCATS=${FLASH_SLIM_TRACE_CATS:-$CATS}
NC=8; ST=1024; SE=256
cd "$REPO"
if [ -z "${FLASH_SLIM_INNER:-}" ]; then
  mkdir -p "$OUT"
  for f in "$BIN" "$TOOL" "$PD/trace.ids" "$PD/eval.ids" "$PD/manifest.txt"; do [ -e "$f" ] || { echo "FAIL preflight: $f missing"; exit 1; }; done
  [ "$(wc -l < "$PD/trace.ids")" = $((NC * ST)) ] && [ "$(wc -l < "$PD/eval.ids")" = $((NC * SE)) ] || { echo "FAIL preflight: id counts"; exit 1; }
  grep -q "^categories (sequence order) ${CATS//,/ }$" "$PD/manifest.txt" || { echo "FAIL preflight: prompt categories differ from $CATS"; exit 1; }
  {
    echo "date $(date -Is)"; echo "commit $(git rev-parse HEAD)"
    echo "binary $BIN sha256 $(sha256sum "$BIN" | cut -c1-16)"; echo "tool $TOOL sha256 $(sha256sum "$TOOL" | cut -c1-16)"
    echo "gguf $GGUF size $(stat -c %s "$GGUF")"; echo "cover $COVER cats $CATS in $IN"
    grep -E "^(trace|eval)\.ids" "$PD/manifest.txt"
  } > "$OUT/receipt.txt"
  RU=${FLASH_SLIM_REUSE:-}
  if [ -n "$RU" ]; then
    grep -qx "binary $BIN sha256 $(sha256sum "$BIN" | cut -c1-16)" "$RU/receipt.txt" || { echo "FAIL reuse: $RU was run with another binary"; exit 1; }
    grep -q "^identity PASS" "$RU/receipt.txt" && grep -qx "eval.ids lines 2048 sha256 $(sha256sum "$PD/eval.ids" | cut -c1-16)" "$RU/receipt.txt" \
      || { echo "FAIL reuse: $RU has no identity PASS or other eval ids"; exit 1; }
    cp "$RU/R.hid" "$RU/R.hid.n" "$OUT/"
    [ -n "$TRS$TFS" ] || cp "$RU/trace.txt" "$OUT/"
    echo "reuse $RU: R.hid (sha256 $(sha256sum "$OUT/R.hid" | cut -c1-16))$([ -n "$TRS" ] || echo ' and trace.txt'), arms R I not rerun" >> "$OUT/receipt.txt"
  fi
  if [ -n "$TFS" ]; then
    for f in ${TFS//,/ }; do echo "trace file $f lines $(wc -l < "$f") sha256 $(sha256sum "$f" | cut -c1-16) seq $TSEQ cats $TCATS (reused)" >> "$OUT/receipt.txt"; done
  fi
  [ -z "$GP" ] || echo "groups $GP*.k$GK.parts ($(ls "$GP"*.k$GK.parts | wc -l) layers, sha256 of all $(cat $(for l in $(seq 0 47); do echo "$GP$l.k$GK.parts"; done) | sha256sum | cut -c1-16))" >> "$OUT/receipt.txt"
  if [ -n "$TRS" ]; then
    for f in $TRS; do echo "trace batch $f lines $(wc -l < "$f") sha256 $(sha256sum "$f" | cut -c1-16) seq $TSEQ cats $TCATS" >> "$OUT/receipt.txt"; done
  fi
  rc=0
  gpu-wait run --vram 20 --timeout 1800 -- env FLASH_SLIM_INNER=1 FLASH_SLIM_REUSE="$RU" FLASH_SLIM_TRACES="$TRS" FLASH_SLIM_TRACE_FILES="$TFS" FLASH_SLIM_GROUPS="$GP" FLASH_SLIM_GROUP_K="$GK" FLASH_SLIM_TRACE_SEQ="$TSEQ" FLASH_SLIM_TRACE_CATS="$TCATS" Q4X_GGUF="$GGUF" Q4X_BIN="$BIN" FLASH_SLIM_TOOL="$TOOL" \
    FLASH_SLIM_PROMPTS="$PD" HOME="$HOME" bash "$REPO/bench/flash-slim.sh" "$OUT" "$COVER" || rc=$?
  gpu-wait stats --days 1 | tail -3 >> "$OUT/receipt.txt"
  [ $rc = 0 ] || { echo "FAIL job rc $rc, see $OUT/receipt.txt"; exit $rc; }
  for c in ${COVER//,/ }; do
    /usr/bin/time -f "score M-$c %e s %M KB" "$TOOL" score "$GGUF" "$OUT/R.hid" "$OUT/M-$c.hid" $SE $CATS $IN 0 "$PD/eval.ids" > "$OUT/score-$c.log" 2> "$OUT/score-$c.time" \
      || { echo "FAIL score M-$c: see $OUT/score-$c.log"; exit 1; }
    { echo "score M-$c vs R"; cat "$OUT/score-$c.log" "$OUT/score-$c.time"; } >> "$OUT/receipt.txt"
  done
  cat "$OUT/receipt.txt"
  exit 0
fi

export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2
vram() { for d in /sys/class/drm/card*/device; do [ -f $d/mem_info_vram_total ] && awk -v t=$(cat $d/mem_info_vram_total) -v u=$(cat $d/mem_info_vram_used) 'BEGIN { if (t > 20e9) printf "%.2f", (t - u) / 2^30 }'; done; }
ram() { awk '/MemAvailable/ { printf "%.1f", $2 / 2^20 }' /proc/meminfo; }
# arm NAME IDS SEQLEN TMAX ENV...: one q4x process, log OUT/NAME.log, parameters read back
arm() {
  local name=$1 ids=$2 seq=$3 tmax=$4; shift 4
  local n; n=$(wc -l < "$ids")
  echo "arm $name start vram_free_gb $(vram) ram_avail_gb $(ram) env[Q4X_PREFILL=1 Q4X_SEQ=$seq Q4X_TMAX=$tmax $*]" >> "$OUT/receipt.txt"
  env Q4X_PREFILL=1 Q4X_SEQ=$seq Q4X_TMAX=$tmax "$@" /usr/bin/time -f 'wall %e s rss %M KB' "$BIN" "$GGUF" 1 $(cat "$ids") > "$OUT/$name.log" 2>&1 \
    || { echo "FAIL arm $name: exit, see $OUT/$name.log" | tee -a "$OUT/receipt.txt"; exit 1; }
  grep -q "^prompt prefill tokens $n sequences $((n / seq)) " "$OUT/$name.log" \
    || { echo "FAIL arm $name: no 'prompt prefill tokens $n sequences $((n / seq))' line" | tee -a "$OUT/receipt.txt"; exit 1; }
  echo "arm $name $(grep '^prompt ' "$OUT/$name.log") | $(grep '^expert misses' "$OUT/$name.log") | $(grep -h '^q4x: keep' "$OUT/$name.log" || echo 'no keep') | $(grep '^wall ' "$OUT/$name.log") | vram_free_gb_after $(vram) ram_avail_gb $(ram)" >> "$OUT/receipt.txt"
}
hid() {
  local name=$1
  [ "$(cat "$OUT/$name.hid.n" 2>/dev/null)" = $((NC * SE)) ] || { echo "FAIL arm $name: hidden rows $(cat "$OUT/$name.hid.n" 2>/dev/null) want $((NC * SE))" | tee -a "$OUT/receipt.txt"; exit 1; }
  echo "arm $name hidden rows $((NC * SE)) sha256 $(sha256sum "$OUT/$name.hid" | cut -c1-16)" >> "$OUT/receipt.txt"
}
echo "job vram_free_gb $(vram) ram_avail_gb $(ram)" >> "$OUT/receipt.txt"
if [ -z "${FLASH_SLIM_REUSE:-}" ]; then
rm -f "$OUT/R.hid" "$OUT/R.hid.n" "$OUT/I.hid" "$OUT/I.hid.n"
arm T "$PD/trace.ids" $ST 8192 Q4X_EXPERTS="$OUT/trace.txt"
for il in $(seq 0 47); do for e in $(seq 0 511); do echo "$il $e"; done; done > "$OUT/keep-all.txt"
arm R "$PD/eval.ids" $SE 2048 Q4X_HIDDEN="$OUT/R.hid" Q4X_HIDDEN_F32=1
hid R
arm I "$PD/eval.ids" $SE 2048 Q4X_HIDDEN="$OUT/I.hid" Q4X_HIDDEN_F32=1 Q4X_KEEP="$OUT/keep-all.txt"
hid I
grep -q "^q4x: keep 24576 of 24576 " "$OUT/I.log" || { echo "FAIL arm I: keep-all not read back" | tee -a "$OUT/receipt.txt"; exit 1; }
cmp -s "$OUT/R.hid" "$OUT/I.hid" || { echo "FAIL identity: I.hid differs from R.hid" | tee -a "$OUT/receipt.txt"; exit 1; }
echo "identity PASS: I.hid == R.hid byte for byte" >> "$OUT/receipt.txt"
fi
TLIST=$OUT/trace.txt
[ -z "$TFS" ] || TLIST=$TFS
if [ -n "$TRS" ]; then
  TLIST=""; k=0
  for f in $TRS; do
    k=$((k + 1))
    arm T$k "$f" $TSEQ 2048 Q4X_EXPERTS="$OUT/trace-$k.txt"
    TLIST="$TLIST${TLIST:+,}$OUT/trace-$k.txt"
  done
fi
for c in ${COVER//,/ }; do
  rm -f "$OUT/M-$c.hid" "$OUT/M-$c.hid.n"
  sq=$([ -n "$TRS$TFS" ] && echo $TSEQ || echo $ST); ct=$([ -n "$TRS$TFS" ] && echo $TCATS || echo $CATS)
  if [ "${c#g}" != "$c" ]; then
    "$TOOL" gkeep "$GP" $GK "$TLIST" $sq "${c#g}" "$OUT/keep-$c.txt" $ct $IN > "$OUT/keep-$c.log" || { echo "FAIL gkeep $c: see $OUT/keep-$c.log" | tee -a "$OUT/receipt.txt"; exit 1; }
  else
    "$TOOL" keep "$TLIST" $sq "$c" "$OUT/keep-$c.txt" $ct $IN > "$OUT/keep-$c.log" || { echo "FAIL keep $c: see $OUT/keep-$c.log" | tee -a "$OUT/receipt.txt"; exit 1; }
  fi
  cat "$OUT/keep-$c.log" >> "$OUT/receipt.txt"
  arm M-$c "$PD/eval.ids" $SE 2048 Q4X_HIDDEN="$OUT/M-$c.hid" Q4X_HIDDEN_F32=1 Q4X_KEEP="$OUT/keep-$c.txt" Q4X_EXPERTS="$OUT/trace-M-$c.txt"
  hid M-$c
  bad=$(awk 'NR == FNR { if ($0 !~ /^#/) k[$1 " " $2] = 1; next } { n++; for (j = 2; j <= NF; j++) if (!(($1 " " $j) in k)) b++ } END { printf "%d %d", b + 0, n + 0 }' "$OUT/keep-$c.txt" "$OUT/trace-M-$c.txt")
  [ "${bad% *}" = 0 ] && [ "${bad#* }" = $((48 * NC * SE)) ] || { echo "FAIL arm M-$c: picks outside the keep set / trace lines: $bad" | tee -a "$OUT/receipt.txt"; exit 1; }
  echo "arm M-$c mask read back: 0 of $((48 * NC * SE * 10)) picks outside the keep set" >> "$OUT/receipt.txt"
  kept=$(grep -v '^#' "$OUT/keep-$c.txt" | wc -l)
  grep -q "^q4x: keep $kept of 24576 " "$OUT/M-$c.log" || { echo "FAIL arm M-$c: keep count $kept not read back" | tee -a "$OUT/receipt.txt"; exit 1; }
done
echo "job PASS: masked arms ${COVER}" >> "$OUT/receipt.txt"
