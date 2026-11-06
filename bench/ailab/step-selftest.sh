#!/usr/bin/env bash
# usage: bench/ailab/step-selftest.sh [OUTDIR]      (CPU only: stub engine + stub llama-server, no GPU)
# Negative controls for the P6 soak verdict of step.sh: a flat run PASSes, VRAM growing 30 MB per step over a 10-step soak
# (second half +150 MB) FAILs with "VRAM drift", growth of 5 MB per step (second half +25 MB) PASSes (under the 50 MB bar).
# Exit 0 = every case behaved; anything else prints FAIL <case>: <reason>.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-.work/ailab/step-selftest}; rm -rf "$out"; mkdir -p "$out"
fails=0
case_run() {  # name want_rc want_text grow
  local name=$1 want=$2 text=$3 grow=$4 rc=0
  STEP_STUB=1 SOAK_N=6 SOAK_STEPS=10 STUB_VRAM_GROW="$grow" bench/ailab/step.sh --soak "$out/$name" > "$out/$name.log" 2>&1 || rc=$?
  if [ "$rc" -ne "$want" ] || ! grep -q "$text" "$out/$name.log"; then
    echo "FAIL $name: rc=$rc (want $want), text '$text' $(grep -c "$text" "$out/$name.log" || :)x in $out/$name.log"; fails=$((fails + 1))
  else echo "PASS $name: rc=$rc, '$text' seen"; fi
}
case_run flat 0 "^PASS step" 0
case_run small-growth 0 "^PASS step" 5000000
case_run leak 1 "FAIL soak: VRAM drift" 30000000
[ "$fails" -eq 0 ] || { echo "FAIL step-selftest: $fails case(s)"; exit 1; }
echo "PASS step-selftest"
