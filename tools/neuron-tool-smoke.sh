#!/usr/bin/env bash
# Run under gpu-wait: the brain_ask loop (layer 2) and the checked write (layer 4) through baro serve.
set -euo pipefail
model=${1:?usage: neuron-tool-smoke.sh MODEL.gguf [PORT]}
port=${2:-8794}
log=.work/neuron-tool-$port.log
inbox=$PWD/.work/neuron-inbox.md; rm -f "$inbox"
BARO_TMAX=16384 BARO_KVQ=int8 BARO_NEURONS_INBOX=$inbox BARO_LOG_RENDER=1 tools/baro serve "$model" --port "$port" > "$log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
url=localhost:$port/v1
for _ in $(seq 400); do
  curl -sf -o /dev/null "$url/chat/completions" -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16,"neurons":false}' && break
  kill -0 $srv 2>/dev/null || { tail -5 "$log"; echo "FAIL server: exited"; exit 1; }
  sleep 1
done
q='In the mojo-baro repo, what must a kernel change name before lane-merge accepts it? Use brain_ask.'
out=$(curl -s --max-time 200 "$url/chat/completions" -H 'content-type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"temperature\":0}")
echo "answer: $(jq -r '.choices[0].message.content // .error' <<<"$out" | tail -c 500)"
grep 'neurons' "$log" | cut -c1-120 | tail -5
jq -r '.choices[0].message.content // ""' <<<"$out" | sed 's/.*<\/think>//' | grep -qi wavewait || { echo "FAIL answer: no wavewait after thinking"; exit 1; }
grep -q 'neurons tool:' "$log" || { echo "FAIL tool: model made no call"; exit 1; }
code=$(curl -s -o /dev/null -w '%{http_code}' "$url/neurons" -H 'content-type: application/json' -d '{"question":"q","answer":"a"}')
[ "$code" = 400 ] || { echo "FAIL write: unchecked got $code"; exit 1; }
curl -sf "$url/neurons" -H 'content-type: application/json' -d '{"question":"q","answer":"a","checker":"smoke","checked":true}' >/dev/null
grep -q 'Checked by smoke' "$inbox" || { echo "FAIL write: inbox"; exit 1; }
echo "PASS neuron-tool-smoke"
