#!/usr/bin/env bash
# usage: capture.sh MODEL.gguf OUTDIR [PORT]
# Starts the stock launcher (tools/baro serve, BARO_TMAX=16384, BARO_NEURONS=0) on PORT (default 18520), then saves for
# the tool question in question.json: health.json, rendered.txt (POST /apply-template), raw-1..3.txt (the model's raw
# text for that prompt through /v1/completions, thinking on, temperature 0.6 top_p 0.95 top_k 20, max_tokens 16000)
# and chat-1.json (plain /v1/chat/completions with the tools array: what a client gets from the server today).
# Run it inside the queue: gpu-wait run --timeout 900 --vram N -- bash -c "cd REPO && THIS MODEL OUT > OUT/job.log 2>&1"
# (gpu-wait drops env and stdin). Build the serve cache on CPU first: tools/baro serve MODEL --no-serve.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
model=$(readlink -f "${1:?usage: capture.sh MODEL.gguf OUTDIR [PORT]}")
mkdir -p "${2:?OUTDIR}"; out=$(readlink -f "$2"); port=${3:-18520}
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../../.." && pwd)
q="$here/question.json"
cd "$repo"
setsid env BARO_TMAX=16384 BARO_NEURONS=0 tools/baro serve "$model" --port "$port" > "$out/server.log" 2>&1 & spid=$!
trap 'kill -TERM -- "-$spid" 2>/dev/null || true; sleep 3; kill -KILL -- "-$spid" 2>/dev/null || true' EXIT
base="http://127.0.0.1:$port"
for _ in $(seq 300); do curl -sf -m 2 -o /dev/null "$base/health" && break; sleep 1; done
curl -sf -m 5 "$base/health" > "$out/health.json" || fail start "server never answered /health, see $out/server.log"
tmax=$(jq -r .limits.tmax "$out/health.json")
[ "$tmax" -ge 16384 ] 2>/dev/null || fail tmax "/health limits.tmax is $tmax, need 16384 or more"
echo "server up: $(jq -c .limits "$out/health.json")"
curl -sf -m 30 -H 'content-type: application/json' -d @"$q" "$base/apply-template" | jq -j .prompt > "$out/rendered.txt" || fail template "POST /apply-template failed"
[ -s "$out/rendered.txt" ] || fail template "rendered prompt is empty"
S='{"temperature":0.6,"top_p":0.95,"top_k":20,"max_tokens":16000}'
jq -n --rawfile p "$out/rendered.txt" --argjson s "$S" '{prompt:$p} + $s' > "$out/completion.req.json"
for i in 1 2 3; do
  curl -sf -m 600 -H 'content-type: application/json' -d @"$out/completion.req.json" "$base/v1/completions" > "$out/completion-$i.json" || fail completion "request $i failed"
  jq -j '.choices[0].text' "$out/completion-$i.json" > "$out/raw-$i.txt"
  [ -s "$out/raw-$i.txt" ] || fail completion "raw answer $i is empty"
  echo "raw-$i: $(wc -c < "$out/raw-$i.txt") bytes, finish $(jq -r '.choices[0].finish_reason' "$out/completion-$i.json")"
done
jq --argjson s "$S" '. + $s' "$q" > "$out/chat.req.json"
curl -sf -m 600 -H 'content-type: application/json' -d @"$out/chat.req.json" "$base/v1/chat/completions" > "$out/chat-1.json" || fail chat "plain chat request failed"
echo "chat-1: finish $(jq -r '.choices[0].finish_reason' "$out/chat-1.json")"
echo "DONE capture $out"
