#!/usr/bin/env bash
# Resume quality.sh after its arms: score the existing task ids on CPU, then the llama.cpp perplexity step. For the run where scoring crashed
# on a 15,284-digit integer (B, 2026-11-16): the engine and llama.cpp arms in OUTDIR/task are kept, nothing is regenerated.
# usage: .work/nerkyor/quality-tail.sh TAG GGUF OUTDIR VRAM_GB
set -euo pipefail
cd "$(dirname "$0")/../.."
usage="usage: .work/nerkyor/quality-tail.sh TAG GGUF OUTDIR VRAM_GB"
tag=${1:?$usage}; gguf=${2:?$usage}; out=$(realpath "${3:?$usage}"); vram=${4:?$usage}
PY=$PWD/.venv/bin/python3; LB=$HOME/llama.cpp/build/bin; WIKI=$HOME/Models/quant-lab/wikitext-2-raw/wiki.test.raw
die() { echo "FAIL $1: $2" | tee -a "$out/SUMMARY.txt"; exit 1; }
ok() { echo "OK $tag $1: $2" | tee -a "$out/SUMMARY.txt"; }
for f in "$out/task/ours-ids.json" "$out/task/llama-ids.json" "$out/task/prompts.json" "$gguf" "$WIKI"; do [ -s "$f" ] || die setup "missing $f"; done
TOKP=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
"$LB/llama-server" -m "$gguf" -ngl 0 -c 8192 -t 8 --host 127.0.0.1 --port "$TOKP" > "$out/tok-server-tail.log" 2>&1 &
TOKPID=$!
trap 'kill $TOKPID 2>/dev/null || true' EXIT
for _ in $(seq 600); do curl -sf "localhost:$TOKP/health" >/dev/null 2>&1 && break; kill -0 $TOKPID 2>/dev/null || die tok "cpu tokenizer server exited"; sleep 1; done
"$PY" bench/quality-task-ids.py score --tok-url "http://127.0.0.1:$TOKP" --out "$out/task" >> "$out/task.log" 2>&1 || die score "$out/task.log"
ok task "$(tail -1 "$out/task.log")"
ok finish "ours $(jq -c '[.items[].done.finish]|group_by(.)|map({(.[0]|tostring):length})|add' "$out/task/ours-ids.json") llama $(jq -c '[.items[].stop_type]|group_by(.)|map({(.[0]|tostring):length})|add' "$out/task/llama-ids.json")"
gpu-wait run --vram "$vram" --priority 20 --timeout 900 --label "q-$tag-ppl" -- bash -c '"$1" -m "$2" -f "$3" -c 512 --chunks 8 -ngl 99 -fa on -ctk f16 -ctv f16 -t 8 > "$4" 2>&1' \
  _ "$LB/llama-perplexity" "$gguf" "$WIKI" "$out/ppl-llama.log" || die ppl "$out/ppl-llama.log"
grep -q 'Final estimate' "$out/ppl-llama.log" || die ppl "no Final estimate in $out/ppl-llama.log"
ok ppl "$(grep 'Final estimate' "$out/ppl-llama.log")"
echo "PASS quality-tail $tag $out"
