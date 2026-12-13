#!/usr/bin/env bash
# wavewait capture of every new spark kernel (goldens bench/ww-golden/, receipts exchange/receipts/features/spark/ww/).
# Each capture is its own gpu-wait job inside bench/ww.sh: run this script OUTSIDE gpu-wait.
# Usage: bench/feat/spark/ww-capture.sh [KERNEL ...]  (default: all five)
set -uo pipefail
cd "$(dirname "$0")/../../.."
O=$PWD/.work/feat/spark/out; L=$PWD/.work/feat/spark/long
PACK=${PACK:-$HOME/.cache/baro/llama-531b581265e3c68f/packs/6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83}
ENG=${ENG:-$O/lane-engine}
mkdir -p "$O/ww" exchange/receipts/features/spark/ww
python3 bench/feat/spark/reqs.py req 1 bench/mtp-prompts/p01-water.tokens 24 --json '{"lora":[["a",1]]}' > "$O/ww/lora.req"
python3 bench/feat/spark/reqs.py req 1 bench/mtp-prompts/p01-water.tokens 24 > "$O/ww/plain.req"
python3 bench/feat/spark/reqs.py req 1 "$L/p1.ids" 200 > "$O/ww/evict.req"
want=${*:-amar_lora_apply amar_attn_score_logits amar_attn_score amar_kv_gather amar_kv_scatter amar_rope_qkv_p}
rc=0
for k in $want; do
  case $k in
    amar_lora_apply) req=$O/ww/lora.req; knobs=(BARO_LORA="a=$O/lt/a.blor");;
    amar_rope_qkv_p) req=$O/ww/plain.req; knobs=();;
    *) req=$O/ww/evict.req; knobs=(BARO_KV_EVICT=snap);;
  esac
  d=$O/ww/$k
  if bench/ww.sh "^$k" bench/feat/spark/ww-serve.sh "$PACK" "$d" WRAP_ENGINE="$ENG" WRAP_REQ="$req" ${knobs[@]+"${knobs[@]}"}; then
    cp "$d/ww.json" "exchange/receipts/features/spark/ww/$k.json"; cp "$d/classes.txt" "exchange/receipts/features/spark/ww/$k.classes.txt"; cp "$d/arm.txt" "exchange/receipts/features/spark/ww/$k.arm.txt"
    case $k in
      amar_rope_qkv_p) ;;
      amar_lora_apply) cp "$d/ww.json" bench/ww-golden/amar_lora_apply.json;;
      amar_kv_gather|amar_kv_scatter) cp "$d/ww.json" "bench/ww-golden/amar_kv_${k#amar_kv_}.json";;
      amar_attn_score_logits|amar_attn_score) cp "$d/ww.json" "bench/ww-golden/$k.json";;
    esac
  else
    echo "FAIL ww $k"; rc=1
  fi
done
exit $rc
