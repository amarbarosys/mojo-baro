#!/usr/bin/env bash
# plain-serve-check.sh MODEL.gguf [PORT]: the user path end to end. `tools/baro serve MODEL` (plain or baked GGUF),
# wait for /health, one chat request (max_tokens 16000, the 16K floor), PASS when the reply has text.
# Run it under gpu-wait: gpu-wait run --timeout 900 --vram 8 -- bench/plain-serve-check.sh MODEL.gguf
# env BARO_CACHE passes through to tools/baro (put inside the queued command: gpu-wait carries no env).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
model=${1:?usage: plain-serve-check.sh MODEL.gguf [PORT]}; port=${2:-18431}
out=$here/.work/plain-serve-check; mkdir -p "$out"
log=$out/serve-$port.log
# a user's box has no brain-ask binary: emulate that unless the caller sets BARO_BRAIN_ASK
# BARO_SERVE_ARGS: extra serve options for an arm (e.g. "--mode long"); the arm is read back from the log below
# shellcheck disable=SC2086
BARO_BRAIN_ASK=${BARO_BRAIN_ASK:-/nonexistent} "$here/tools/baro" serve "$model" --port "$port" ${BARO_SERVE_ARGS:-} > "$log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true' EXIT
code=000
for _ in $(seq 600); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health" || true)
  [ "$code" = 200 ] && break
  kill -0 $pid 2>/dev/null || { tail -20 "$log"; echo "FAIL serve: baro exited before /health answered ($log)"; exit 1; }
  sleep 1
done
[ "$code" = 200 ] || { tail -20 "$log"; echo "FAIL health: no 200 after 600 s ($log)"; exit 1; }
t0=$(date +%s.%N)
resp=$(curl -s --max-time 300 "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":16000,"temperature":0}')
t1=$(date +%s.%N)
printf '%s\n' "$resp" > "$out/response-$port.json"
text=$(jq -r '.choices[0].message.content // empty' <<<"$resp")
fin=$(jq -r '.choices[0].finish_reason // empty' <<<"$resp")
ntok=$(jq -r '.usage.completion_tokens // "?"' <<<"$resp")
grep -E '^(plain GGUF|receipt:|mode:|\[[123]/3\])|BARO_KVQ:|TMAX' "$log" || true
echo "reply: ${text:0:200}"
[ -n "$text" ] || { echo "$resp" | head -c 600; echo; echo "FAIL chat: no message content ($out/response-$port.json)"; exit 1; }
# the answer is known: a reply without it, or one that ran to the cap, is a failure however much text it has
grep -qi paris <<<"$text" || { echo "FAIL chat: reply does not contain Paris ($out/response-$port.json)"; exit 1; }
[ "$fin" = stop ] || { echo "FAIL chat: finish_reason=$fin after $ntok tokens, expected stop"; exit 1; }
echo "PASS plain-serve-check $(basename "$model") chat_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN {printf "%.2f", b - a}') tokens=$ntok finish=$fin"
