#!/usr/bin/env bash
# Live check of `baro chat` the way a user meets it: baro-serve + a real engine on the card, one prompt through
# tools/baro chat -p. PASS needs a non-empty reply, the stats line from the server's usage/timings, and no fabricated
# "swarm" key in the raw streamed timings (removed 2026-10-11), and --no-think must yield a reply with no <think> (the
# Qwythos template honours enable_thinking; this pack has no tokenizer-meta.json, so the template file is passed).
# usage: bench/tests/baro-chat-live.sh [ENGINE] [PACK] [TEMPLATE]
set -euo pipefail
cd "$(dirname "$0")/../.."
eng=${1:-.work/preflight/engine-dense}; pack=${2:-.work/engine-pack-q4}; tpl=${3:-tests/minja-corpus/qwythos-9b-claude-mythos-5-1m-mtp-bf16.jinja}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ] && command -v gpu-wait >/dev/null; then
  exec gpu-wait run --vram 22 --timeout 600 -- "$0" "$eng" "$pack" "$tpl"
fi
t=.work/baro-chat-live; rm -rf "$t"; mkdir -p "$t"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$pack/tokenizer.json" --chat-template-file "$tpl" --port "$port" > "$t/serve.out" 2> "$t/serve.err" & sp=$!
trap 'pkill -TERM -P $sp 2>/dev/null || :; kill $sp 2>/dev/null || :; wait $sp 2>/dev/null || :' EXIT
for _ in $(seq 240); do curl -sf "127.0.0.1:$port/health" > /dev/null && grep -q "$port" "$t/serve.err" "$t/serve.out" && break; sleep 0.5; done
curl -sf "127.0.0.1:$port/health" > /dev/null || { echo "FAIL serve: never healthy, see $t/serve.err"; exit 1; }
tools/baro chat --url "127.0.0.1:$port" --no-think --max-tokens 24 -p "Name the capital of France in one word." > "$t/reply" 2> "$t/stats" || { echo "FAIL baro chat exit $?: $(cat "$t/stats")"; exit 1; }
curl -sN "127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":4,"chat_template_kwargs":{"enable_thinking":false}}' > "$t/raw.sse"
echo "reply: $(tr '\n' ' ' < "$t/reply" | cut -c1-120)"; echo "stats: $(tail -1 "$t/stats")"
[ -n "$(tr -d '[:space:]' < "$t/reply")" ] || { echo "FAIL empty reply"; exit 1; }
if grep -q '<think>' "$t/reply"; then echo "FAIL --no-think reply still thinks"; exit 1; fi
grep -qE '\[[0-9]+ tok · [0-9.]+ tok/s' "$t/stats" || { echo "FAIL no stats line"; exit 1; }
grep -q '"timings"' "$t/raw.sse" || { echo "FAIL raw stream has no timings, see $t/raw.sse"; exit 1; }
if grep -q '"swarm"' "$t/raw.sse"; then echo "FAIL fabricated swarm key still in timings"; exit 1; fi
echo "PASS baro-chat live (port $port)"
