#!/usr/bin/env bash
# Interleaved A/B/C speed benchmark: mojo-baro (serve/muse_glimmer.mojo) vs llama.cpp base vs llama.cpp + DFlash2-Q8_0.
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${MUSE_GGUF:-/home/mario/Models/Muse-Glimmer-30B-Esper4-GGUF/ValiantLabs_Muse-Glimmer-30B-Esper4-Q4_K_M.gguf}"
DRAFT="${MUSE_DRAFT:-/home/mario/Models/Muse-Glimmer-30B-DFlash2-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf}"
LLAMA_SRV="${MUSE_LLAMA_SERVER:-/home/mario/Models/engines/llama.cpp/build/bin/llama-server}"
PACK="${BARO_PACK:-$PWD/.work/muse-glimmer-pack}"
MOJO_BIN="${MUSE_MOJO_BIN:-$PWD/.work/muse-glimmer/engine}"
OUT="${1:-.work/muse-glimmer/bench-256}"
N="${2:-256}"

mkdir -p "$OUT"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --exclusive --vram 21 --timeout 240 -- bash "$(readlink -f "$0")" "$OUT" "$N"
fi

PROMPT_FILE="$OUT/p68.ids"
if [ ! -f "$PROMPT_FILE" ]; then
  cp .work/muse-glimmer/chat-parity2/prompt.ids "$PROMPT_FILE"
fi

run_llama() {
  local tag=$1
  local extra=$2
  local port=18110
  # shellcheck disable=SC2086
  $LLAMA_SRV -m "$GGUF" $extra -ngl 99 -fa on -c 8192 --host 127.0.0.1 --port "$port" > "$OUT/$tag.log" 2>&1 &
  local pid=$!
  trap "kill -TERM $pid 2>/dev/null || true; wait $pid 2>/dev/null || true" RETURN
  for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$port/health" | grep -q '"status":"ok"'; then break; fi
    sleep 1
  done
  python3 - "$port" "$PROMPT_FILE" "$N" "$tag" <<'PY'
import json, sys, urllib.request
port, pfile, n, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
toks = [int(x) for x in open(pfile).read().split()]
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=json.dumps({
        "prompt": toks,
        "n_predict": n,
        "temperature": 0.0,
        "cache_prompt": False,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
tm = resp["timings"]
print(f"{tag}: prompt_tok_s={tm['prompt_per_second']:.2f} decode_tok_s={tm['predicted_per_second']:.2f} n={tm['predicted_n']} draft_acc={tm.get('draft_n_accepted',0)}/{tm.get('draft_n',0)}")
PY
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  trap - RETURN
  sleep 1
}

{
  echo "=== muse-glimmer-speed N=$N (68-tok prompt, greedy) ==="
  date -Iseconds
  sha256sum "$MOJO_BIN" "$LLAMA_SRV"
} | tee "$OUT/receipt.txt"

for r in 1 2; do
  MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 BARO_PACK="$PACK" BARO_PROMPT="$PROMPT_FILE" BARO_GEN="$N" \
    "$MOJO_BIN" > "$OUT/mojo-$r.log" 2>&1
  pf_s=$(grep -oP 'prefill_s: \K[0-9.]+' "$OUT/mojo-$r.log")
  gen_s=$(grep -oP 'tok/s_gen: \K[0-9.]+' "$OUT/mojo-$r.log")
  pf_tps=$(python3 -c "print(f'{68/float(\"$pf_s\"):.2f}')")
  echo "mojo-$r: prompt_tok_s=$pf_tps decode_tok_s=$gen_s (prefill_s=$pf_s)" | tee -a "$OUT/receipt.txt"

  run_llama "llama-base-$r" "" | tee -a "$OUT/receipt.txt"
  run_llama "llama-dflash2-$r" "-md $DRAFT --spec-type draft-dflash --spec-draft-n-max 15 -ngld 99" | tee -a "$OUT/receipt.txt"
done
