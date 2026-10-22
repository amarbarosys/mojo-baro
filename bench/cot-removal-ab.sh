#!/usr/bin/env bash
# Spark engine before/after removing the BARO_LATENT_COT_STEPS loop (it re-ran rmsnorm only).
# Arms: old engine with COT=4 (what baro-serve exported), old with COT=0 (control), new engine.
# Gate: generated ids equal across all three arms on every prompt. The COT=4 arm has no read-back
# line, so its tok/s against the COT=0 arm is the evidence the loop ran.
# usage: bench/cot-removal-ab.sh OLD_ENGINE NEW_ENGINE PACK OUT ID_FILE...
# Run inside a GPU job: gpu-wait run --vram 6 --timeout 600 -- bench/cot-removal-ab.sh ...
set -euo pipefail
cd "$(dirname "$0")/.."
old=$1; new=$2; pack=$3; out=$4; shift 4
fail() { echo "FAIL $1: $2"; exit 1; }
mkdir -p "$out"
export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 BARO_PACK="$pack" BARO_GEN=64 BARO_SPEC=0
echo "old=$(sha256sum "$old" | cut -c1-16) new=$(sha256sum "$new" | cut -c1-16) pack=$pack gen=64" | tee "$out/arm.txt"
pass=0
for ids in "$@"; do
  p=$(basename "$ids" .ids)
  env BARO_PROMPT="$ids" BARO_LATENT_COT_STEPS=4 "$old" > "$out/$p.old4.log" 2>&1 </dev/null || fail run "$p old4"
  env BARO_PROMPT="$ids" BARO_LATENT_COT_STEPS=0 "$old" > "$out/$p.old0.log" 2>&1 </dev/null || fail run "$p old0"
  env BARO_PROMPT="$ids" "$new" > "$out/$p.new.log" 2>&1 </dev/null || fail run "$p new"
  g() { grep -m1 -iE '^generated:' "$out/$p.$1.log" || true; }
  t() { grep -m1 -oE 'tok/s_gen: [0-9.]+' "$out/$p.$1.log" | cut -d' ' -f2; }
  a=$(g old4); [ -n "$a" ] || fail ids "$p: no generated line"
  [ "$a" = "$(g old0)" ] && [ "$a" = "$(g new)" ] && s=equal || s=DIFF
  echo "$p ids=$s old4=$(t old4) old0=$(t old0) new=$(t new)" | tee -a "$out/summary.txt"
  [ "$s" = equal ] && pass=$((pass + 1))
done
[ "$pass" -eq "$#" ] || fail identity "$pass/$# prompts equal"
echo "PASS cot-removal-ab: $pass/$# prompts, ids equal across old COT=4, old COT=0, new"
