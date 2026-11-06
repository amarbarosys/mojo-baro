#!/usr/bin/env bash
# usage: bench/ailab/step-selftest.sh [OUTDIR]      (CPU only: stub engine + stub llama-server, no GPU)
# Negative controls for the P6 soak verdict of step.sh (10-step soaks, second half = steps 5..9):
#   flat                    PASS
#   tiny   20 kB/step       PASS (0.019 MiB/step, under the 1 GiB per 50,000 steps slope bar)
#   slope  5 MB/step        FAIL "VRAM slope" only (second-half drift +19 MiB is under the 50 MB drift bar)
#   leak   30 MB/step       FAIL "VRAM drift" and "VRAM slope"
#   desktop 0 engine growth, 30 MB/step growth of the CARD only (a browser opening): PASS, the global slope is only printed
# Window headroom (the runner swallows HTTP 400 exceed_context by re-asking WITHOUT tools; 20480 left 4,480 prompt tokens):
#   guard      TMAX 20480: serve.sh refuses ("leaves 4480 prompt tokens")
#   toolong    TMAX 20480 with the guard bypassed (MIN_HEADROOM=0), states padded past 4,480 tokens: the 400 reaches the table, FAIL
#   padded-ok  TMAX 24576, the same padded states: PASS (the control: the padding alone is not the failure)
#   nocache    the engine reports cached 0 (the shared prefix checkpoint is missing): FAIL cached on the second warm ask (MIN_CACHED 3500)
#   pools      POOLS="3 6": two ours arms (ours-p3, ours-p6) plus llama in one run, three rows in the table, PASS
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
pad=$out/states-pad; mkdir -p "$pad"
filler=$(printf 'alpha beta gamma delta %.0s' $(seq 160))
for i in 01 02; do
  jq --arg pad "$filler " '.messages[1].content |= sub("Your diary, last lines:\n- "; "Your diary, last lines:\n- " + $pad)' bench/ailab/states-tp/s$i.json > "$pad/s$i.json"
done
case_step() {  # name want_rc want_text tmax headroom [stub_cached]
  local name=$1 want=$2 text=$3 rc=0
  STUB_CACHED=${6:-3569} STEP_STUB=1 NS=2 STEPS=1 ARMS=ours TMAX="$4" MIN_HEADROOM="$5" STATES_DIR="$PWD/$pad" bench/ailab/step.sh "$out/$name" > "$out/$name.log" 2>&1 || rc=$?
  local files=("$out/$name.log"); for f in "$out/$name"/ours-n2/up.log "$out/$name"/ours-n2/warm.log; do if [ -e "$f" ]; then files+=("$f"); fi; done
  # grep on files, not a `cat | grep -q` pipe: under pipefail the early-exiting grep SIGPIPEs cat and the test flips (guard flaked once)
  if [ "$rc" -ne "$want" ] || ! grep -q "$text" "${files[@]}"; then
    echo "FAIL $name: rc=$rc (want $want), text '$text' not found in $out/$name.log"; fails=$((fails + 1))
  else echo "PASS $name: rc=$rc, '$text' seen"; fi
}
case_step guard 1 "leaves 4480 prompt tokens" 20480 6000
case_step toolong 1 "^FAIL ours n=2" 20480 0
case_step padded-ok 0 "^PASS step" 24576 6000
case_step nocache 1 "FAIL cached" 24576 6000 0
pools_rc=0; STEP_STUB=1 NS=2 STEPS=1 POOLS="3 6" TMAX=24576 bench/ailab/step.sh "$out/pools" > "$out/pools.log" 2>&1 || pools_rc=$?
if [ "$pools_rc" -ne 0 ] || [ "$(grep -cE '^2 +(ours-p3|ours-p6|llama) ' "$out/pools.log")" -ne 3 ]; then echo "FAIL pools: rc=$pools_rc, want 3 table rows"; fails=$((fails + 1)); else echo "PASS pools: ours-p3, ours-p6, llama in one run"; fi
if ! awk -F'\t' '$5 == 400' "$out/toolong/ours-n2/run/posts.tsv" | grep -q exceed; then echo "FAIL toolong: no HTTP 400 exceed_context row in posts.tsv"; fails=$((fails + 1)); fi
[ "$fails" -eq 0 ] || { echo "FAIL step-selftest: $fails case(s)"; exit 1; }
echo "PASS step-selftest"
