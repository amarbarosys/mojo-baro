#!/usr/bin/env bash
# hip-corun-repro.sh BIN PARAMS CORPUS VOCAB F BUDGET_S OUT [WANT] [NEVAL 256] [SEQ 4096]: the Metis trainer's eval-only
# run in a loop while F other HIP compute processes are active (llama-bench on a small GGUF, each its own process).
# Finding (docs/lanes/2026-11-21-eval-flake-report.md): on gfx1100, kernel 7.3.5, hsa-rocr 10.1, 4 active fillers turn
# about half of the evals into NaN, an abort on a GPU page fault, or a finite wrong value (kernel log: sq_intr ... priv 1,
# the wave save/restore trap handler). It is the gate for any fix of that (driver knob, gpu-wait cap): 0 bad at F = 4.
# Run it ALONE on the card: the fillers corrupt the results of every co-running HIP job. A non-shared job still joins
# shared jobs, so declare the whole card (--vram 24) and check `gpu-wait list` shows no second running job.
#   gpu-wait run --timeout 300 --vram 24 -- hip-corun-repro.sh BIN P C VOC 4 240 OUT
# WANT = the clean value; without it the first eval runs before the fillers start and is the reference.
# Env: LLAMA_BIN (dir with llama-bench, HIP build), FILL_GGUF. OUT/runs.txt: one line per eval (fillers alive, KFD
# processes, KFD queues, value, rc, ms); OUT/klog.txt: amdgpu fault lines of the window.
# Prints "PASS corun ..." (0 bad) or "FAIL corun: ..." (exit 1).
set -uo pipefail
export LC_ALL=C
fail() { echo "FAIL $1: $2"; exit 1; }
BIN=${1:?BIN}; P=${2:?PARAMS.f32}; C=${3:?CORPUS.u16}; VOC=${4:?VOCAB}; F=${5:?FILLERS}; BUD=${6:?BUDGET_S}; OUT=${7:?OUT}
WANT=${8:-}; NE=${9:-256}; SEQ=${10:-4096}
LB=${LLAMA_BIN:-/home/mario/Models/llama.cpp/build/bin}
M=${FILL_GGUF:-/home/mario/Projects/mojo/mojo-baro/.work/mx/gate/metis-73m-x4096.q8_0.gguf}
[ -x "$BIN" ] && [ -s "$P" ] && [ -s "$C" ] && [ -s "$VOC" ] || fail input "need $BIN $P $C $VOC"
[ "$F" -eq 0 ] || { [ -x "$LB/llama-bench" ] && [ -s "$M" ]; } || fail input "need $LB/llama-bench $M"
mkdir -p "$OUT"; : > "$OUT/runs.txt"; start=$(date '+%F %T'); K=/sys/class/kfd/kfd/proc
one() {  # sets bpb, rc, ms
  local out s; s=$(date +%s%N)
  out=$("$BIN" toks 0 4 1 - "$NE" corpus="$C" vocab="$VOC" seq="$SEQ" init="$P" 2>&1); rc=$?
  bpb=$(echo "$out" | awk '$1 == "RESULT" {print $4}'); bpb=${bpb:-none}; ms=$(( ($(date +%s%N) - s) / 1000000 ))
}
[ -n "$WANT" ] || { one; WANT=$bpb; echo "0 F=0 ref bpb=$bpb rc=$rc ${ms}ms" >> "$OUT/runs.txt"; }
case $WANT in none | nan | -nan | inf | -inf) fail reference "the clean run gave $WANT" ;; esac
pids=()
trap 'kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null' EXIT
for i in $(seq 1 "$F"); do
  LD_LIBRARY_PATH=$LB "$LB/llama-bench" -m "$M" -ngl 99 -p 512 -n 128 -r 100000 -o csv > "$OUT/fill$i.log" 2>&1 &
  pids+=($!)
done
[ "$F" -eq 0 ] || sleep 10
t0=$(date +%s); n=0; bad=0; nan=0; crash=0; wrong=0; alive=0
while [ $(( $(date +%s) - t0 )) -lt "$BUD" ]; do
  n=$((n + 1)); alive=0
  for p in ${pids[@]+"${pids[@]}"}; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  np=$(ls $K 2>/dev/null | wc -l); nq=$(ls -d $K/*/queues/* 2>/dev/null | wc -l)
  one
  echo "$n F=$F alive=$alive kfd=$np queues=$nq bpb=$bpb rc=$rc ${ms}ms $(date +%T)" >> "$OUT/runs.txt"
  case $bpb in
    "$WANT") ;;
    none) bad=$((bad + 1)); crash=$((crash + 1)) ;;
    nan | -nan | inf | -inf) bad=$((bad + 1)); nan=$((nan + 1)) ;;
    *) bad=$((bad + 1)); wrong=$((wrong + 1)) ;;
  esac
done
journalctl -k --since "$start" --no-pager 2>/dev/null | grep -E 'amdgpu.*(fault|sq_intr|reset|timeout)' > "$OUT/klog.txt"
[ "$alive" -eq "$F" ] || fail fillers "$alive of $F fillers alive at the end (see $OUT/fill1.log): the arm is not F=$F"
s="F=$F runs=$n bad=$bad (nan $nan, crash $crash, wrong $wrong) want=$WANT klog=$(wc -l < "$OUT/klog.txt")"
[ "$bad" -eq 0 ] && [ "$n" -gt 0 ] && echo "PASS corun: $s" || fail corun "$s"
