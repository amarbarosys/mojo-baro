#!/usr/bin/env bash
set -euo pipefail
fail(){ echo "FAIL $1: $2"; exit 1; }
ENG=${1:?engine}
PACK=${2:?packdir}
OUT=${3:?outdir}
mkdir -p "$OUT"
printf "1 2 3 4 5\n" > "$OUT/prompt-tokens.txt"
# copy prompt into packdir? spark reads BARO_PACK/prompt-tokens.txt
cp "$OUT/prompt-tokens.txt" "$PACK/prompt-tokens.txt"
run_one(){
  local tag=$1
  BARO_PACK="$PACK" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=10 BARO_GEN=16 \
    "$ENG" > "$OUT/$tag.out" 2> "$OUT/$tag.err" || fail run "$tag exit $?"
  grep -q '^generated:' "$OUT/$tag.out" || fail generated "missing generated line ($tag)"
  grep '^generated:' "$OUT/$tag.out" | tail -1 | sed 's/^generated: //' > "$OUT/$tag.ids"
  grep '^tok/s_gen:' "$OUT/$tag.out" | tail -1 | awk '{print $2}' > "$OUT/$tag.tps"
}
run_one r1
run_one r2
ids1=$(cat "$OUT/r1.ids"); ids2=$(cat "$OUT/r2.ids")
tps1=$(cat "$OUT/r1.tps"); tps2=$(cat "$OUT/r2.tps")
echo "r1_ids=$ids1" | tee "$OUT/receipt.txt"
echo "r2_ids=$ids2" | tee -a "$OUT/receipt.txt"
echo "r1_tps=$tps1" | tee -a "$OUT/receipt.txt"
echo "r2_tps=$tps2" | tee -a "$OUT/receipt.txt"
[ "$ids1" = "$ids2" ] || fail parity "ids differ"
echo "PASS metis-63m-smoke deterministic 16 tokens" | tee -a "$OUT/receipt.txt"
