#!/usr/bin/env bash
# Substitute for bench/gemma4-layers.sh while its patched llama-debug (LLAMA_DUMP_DIR) is not on this box: the lane
# gemma4 engine and the engine built from 652dcfd write BARO_DUMP_DIR layer dumps (l_out of all 35 layers, every prompt
# position) for the same 746 prompt ids; the two data.bin files must be byte-equal. This proves step() unchanged by
# the sampling edit; it does not re-prove the llama.cpp cosine bar.
# usage: bench/feat/sample/g4-layers-same.sh ENGINE_LANE ENGINE_BASE PACK IDS_FILE OUT   (one gpu-wait job, env inside)
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ $# -eq 5 ] || { echo "FAIL args: ENGINE_LANE ENGINE_BASE PACK IDS_FILE OUT"; exit 1; }
lane=$(realpath "$1"); base=$(realpath "$2"); pack=$(realpath "$3"); ids=$(realpath "$4"); out=$(realpath -m "$5")
rm -rf "$out"; mkdir -p "$out/lane" "$out/base"
for a in lane base; do
  bin=$lane; [ $a = base ] && bin=$base
  env MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=60 BARO_PACK="$pack" BARO_PROMPT="$ids" BARO_GEN=1 BARO_DUMP_DIR="$out/$a" "$bin" > "$out/$a.log" 2>&1 || { echo "FAIL $a: engine exit, see $out/$a.log"; exit 1; }
  [ -s "$out/$a/data.bin" ] || { echo "FAIL $a: empty dump"; exit 1; }
done
if cmp -s "$out/lane/data.bin" "$out/base/data.bin"; then
  echo "PASS g4-layers-same: $(stat -c %s "$out/lane/data.bin") bytes of layer dumps byte-equal between the lane engine and 652dcfd"
else
  echo "FAIL g4-layers-same: layer dumps differ ($(cmp "$out/lane/data.bin" "$out/base/data.bin" 2>&1 | head -1))"; exit 1
fi
