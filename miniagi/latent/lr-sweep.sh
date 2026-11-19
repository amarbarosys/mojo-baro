#!/usr/bin/env bash
# lr-sweep.sh OUT STEPS: the 63M schedule sweep on a frozen task, one arm at a time inside ONE gpu-wait job.
# Phase A (PHASE=a): constant lr 3e-5 / 1e-4 / 3e-4. Phase B (PHASE=b, LR=winner): warmup 0 vs STEPS/20, each with
# and without linear decay to 0 at STEPS (cycle = budget). Every arm: SEEDS (default 3), the same task flags (TASK),
# validation every STEPS/10 on a fixed stream, sealed HELDOUT test (shuf=2), params kept per arm.
# Ranking is on validation only; HELDOUT is read once, for the frozen winner. Rows: OUT/rows.txt.
#   BIN=.work/g64 PHASE=a miniagi/latent/lr-sweep.sh .work/sw 600
#   text LM: ARM=toks B=32 TASK="corpus=C vocab=V seq=512" (val_bpb, lower is better)
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; N=${2:?STEPS}; W=$(cd "$(dirname "$0")/../.." && pwd)/.work
BIN=${BIN:-$W/g64}; SEEDS=${SEEDS:-1 2 3}; TASK=${TASK:-shuf=2}; EV=${EV:-1024}
[ -x "$BIN" ] || fail bin "$BIN missing"
[ -n "${ARMS:-}" ] && PHASE=x  # ARMS="lr=6e-4 lr=1e-3": explicit arms
case ${PHASE:-a} in
  a) ARMS="lr=3e-5 lr=1e-4 lr=3e-4" ;;
  b) L=${LR:?LR=winner of phase a}; w=$((N / 20))
     ARMS="lr=$L,warmup=0 lr=$L,warmup=$w lr=$L,decay=1 lr=$L,warmup=$w,decay=1" ;;
  x) ;;
  *) fail phase "a or b" ;;
esac
mkdir -p "$O"
for arm in $ARMS; do
  for s in $SEEDS; do
    d="$O/${arm//[=,]/_}/s$s"; mkdir -p "$d"
    "$BIN" ${ARM:-text} "$N" ${B:-256} "$s" "$d" "$EV" ${arm//,/ } $TASK every=$((N / 10)) > "$d/log" 2>&1 || fail run "$arm seed $s (see $d/log)"
    v=$(grep '^EVAL' "$d/log" | tail -1 | awk '{for(i=1;i<NF;i++) if($i=="acc"||$i=="val_bpb") print $(i+1)}')
    echo "$arm seed=$s val_final=$v" | tee -a "$O/rows.txt"
  done
done
