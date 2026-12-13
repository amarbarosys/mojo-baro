#!/usr/bin/env bash
# Kernel tests of kernels/test_spark_feat.mojo on real bytes: a BARO_SP_BYTES dump of the lane engine gives the KV rows.
# Usage (inside gpu-wait): bench/feat/spark/kernel-test.sh OUTDIR
set -uo pipefail
cd "$(dirname "$0")/../../.."
OUT=${1:?usage: kernel-test.sh OUTDIR}; mkdir -p "$OUT"
O=.work/feat/spark/out
PACK=${PACK:-$HOME/.cache/baro/llama-531b581265e3c68f/packs/6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83}
cat bench/mtp-prompts/p*.tokens | tr -s '\n ' ' ' > "$OUT/kvprompt.txt"
env BARO_PACK="$PACK" BARO_PROMPT="$OUT/kvprompt.txt" BARO_GEN=8 BARO_SP_BYTES="$OUT/kv.dump" "$O/lane-engine" > "$OUT/dump.log" 2>&1 || { echo "FAIL dump: engine exit $?: $(tail -2 "$OUT/dump.log")"; exit 1; }
grep -m1 "BARO_SP_BYTES" "$OUT/dump.log"
env BARO_TEST_KV="$OUT/kv.dump" BARO_TEST_PACK="$PACK" "$O/test_spark_feat" 2>&1 | tee "$OUT/test_spark_feat.txt"
tail -1 "$OUT/test_spark_feat.txt" | grep -qx PASS
