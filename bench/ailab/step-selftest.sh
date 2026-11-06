#!/usr/bin/env bash
# usage: bench/ailab/step-selftest.sh [OUTDIR]      (CPU only: stub engine + stub llama-server, no GPU)
# Negative controls for the P6 soak verdict of step.sh (10-step soaks, second half = steps 5..9):
#   flat                    PASS
#   tiny   20 kB/step       PASS (0.019 MiB/step, under the 1 GiB per 50,000 steps slope bar)
#   slope  5 MB/step        FAIL "VRAM slope" only (second-half drift +19 MiB is under the 50 MB drift bar)
#   leak   30 MB/step       FAIL "VRAM drift" and "VRAM slope"
#   desktop 0 engine growth, 30 MB/step growth of the CARD only (a browser opening): PASS, the global slope is only printed
# Exit 0 = every case behaved; anything else prints FAIL <case>: <reason>.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-.work/ailab/step-selftest}; rm -rf "$out"; mkdir -p "$out"
fails=0
case_run() {  # name want_rc want_text grow [global_grow]
  local name=$1 want=$2 text=$3 grow=$4 rc=0
  STEP_STUB=1 SOAK_N=6 SOAK_STEPS=10 STUB_VRAM_GROW="$grow" STUB_GLOBAL_GROW="${5:-0}" bench/ailab/step.sh --soak "$out/$name" > "$out/$name.log" 2>&1 || rc=$?
  if [ "$rc" -ne "$want" ] || ! grep -q "$text" "$out/$name.log"; then
    echo "FAIL $name: rc=$rc (want $want), text '$text' $(grep -c "$text" "$out/$name.log" || :)x in $out/$name.log"; fails=$((fails + 1))
  else echo "PASS $name: rc=$rc, '$text' seen"; fi
}
case_run flat 0 "^PASS step" 0
case_run tiny 0 "^PASS step" 20000
case_run slope 1 "FAIL soak: VRAM slope" 5000000
if grep -q "FAIL soak: VRAM drift" "$out/slope.log"; then echo "FAIL slope: the drift bar fired too, the case does not isolate the slope verdict"; fails=$((fails + 1)); fi
case_run leak 1 "FAIL soak: VRAM drift" 30000000
if ! grep -q "FAIL soak: VRAM slope" "$out/leak.log"; then echo "FAIL leak: the slope bar did not fire"; fails=$((fails + 1)); fi
case_run desktop 0 "^PASS step" 0 30000000
if ! grep -q "^soak global.*slope 28" "$out/desktop.log"; then echo "FAIL desktop: the global slope line is missing or wrong"; fails=$((fails + 1)); fi
[ "$fails" -eq 0 ] || { echo "FAIL step-selftest: $fails case(s)"; exit 1; }
echo "PASS step-selftest"
