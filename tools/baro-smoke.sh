#!/usr/bin/env bash
# One real prompt through `tools/baro serve` or `run`, the way a user meets it. Run under gpu-wait.
set -euo pipefail
export BARO_NEURONS=0
model=${1:?usage: baro-smoke.sh MODEL.gguf [PORT] [serve|run]}
port=${2:-8791}
mode=${3:-serve}
log=.work/baro-smoke-$port.log
BARO_TMAX=16384 tools/baro "$mode" "$model" --port "$port" > "$log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
for _ in $(seq 240); do
  curl -sf "localhost:$port/v1/models" >/dev/null 2>&1 && break
  kill -0 $srv 2>/dev/null || { tail -5 "$log"; echo "FAIL server: exited before ready"; exit 1; }
  sleep 1
done
body='{"messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"max_tokens":16000,"temperature":0}'
out=""
for _ in $(seq 120); do
  out=$(curl -sf --max-time 120 "localhost:$port/v1/chat/completions" -H 'content-type: application/json' -d "$body") && break
  kill -0 $srv 2>/dev/null || break
  sleep 1
done
[ -n "$out" ] || { tail -5 "$log"; echo "FAIL request: no answer"; exit 1; }
txt=$(jq -r '.choices[0].message.content' <<<"$out")
echo "answer: $txt"
[[ $txt == *Paris* ]] || { echo "FAIL answer: no Paris"; exit 1; }
echo "PASS baro-smoke"
