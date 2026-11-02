#!/usr/bin/env bash
# One real prompt through `tools/baro serve`, the way a user meets it. Run under gpu-wait.
set -euo pipefail
model=${1:?usage: baro-smoke.sh MODEL.gguf [PORT]}
port=${2:-8791}
log=.work/baro-smoke-$port.log
BARO_TMAX=16384 tools/baro serve "$model" --port "$port" > "$log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
for _ in $(seq 240); do
  curl -sf "localhost:$port/v1/models" >/dev/null 2>&1 && break
  kill -0 $srv 2>/dev/null || { tail -5 "$log"; echo "FAIL server: exited before ready"; exit 1; }
  sleep 1
done
out=$(curl -sf --max-time 120 "localhost:$port/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"max_tokens":16000,"temperature":0}') \
  || { tail -5 "$log"; echo "FAIL request: no answer"; exit 1; }
txt=$(jq -r '.choices[0].message.content' <<<"$out")
echo "answer: $txt"
[[ $txt == *Paris* ]] || { echo "FAIL answer: no Paris"; exit 1; }
echo "PASS baro-smoke"
