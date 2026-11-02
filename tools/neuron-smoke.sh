#!/usr/bin/env bash
# Run under gpu-wait: one question with BARO_NEURONS on and off through baro serve.
set -euo pipefail
model=${1:?usage: neuron-smoke.sh MODEL.gguf [PORT]}
port=${2:-8793}
log=.work/neuron-smoke-$port.log
BARO_TMAX=16384 BARO_NEURONS=1 tools/baro serve "$model" --port "$port" > "$log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
ask() {
  curl -s --max-time 120 "localhost:$port/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"In mojo-baro, what must a kernel change name before lane-merge accepts it?\"}],\"temperature\":0$1}" | tee -a .work/neuron-smoke.raw | jq -r ".choices[0].message.content // .error.message // .error" | cut -c1-400
}
for _ in $(seq 240); do
  curl -sf -o /dev/null "localhost:$port/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16000,"neurons":false}' && break
  kill -0 $srv 2>/dev/null || { tail -5 "$log"; echo "FAIL server: exited"; exit 1; }
  sleep 1
done
echo "OFF: $(ask ',"neurons":false')"
echo "ON: $(ask '')"
grep -q 'neurons: [1-9]' "$log" || { echo "FAIL neurons: nothing injected"; exit 1; }
[ -n "$(ask "")" ] || { echo "FAIL on: empty answer"; exit 1; }
echo "PASS neuron-smoke"
