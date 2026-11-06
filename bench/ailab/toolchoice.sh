#!/usr/bin/env bash
# usage: gpu-wait run --timeout 600 -- bench/ailab/toolchoice.sh OUTDIR
# Live tool_choice check on one baro-serve (ENGINE, PACK; default the multi-session engine with --parallel 4):
# parity state s07 sent with tool_choice none / required / {"function":{"name":"say"}} / an unknown name.
# Pass: none -> no tool_calls; required -> exactly one tool call; named -> exactly one call to "say";
# unknown name -> HTTP 400. Exit 0 pass, 1 fail.
set -euo pipefail
[ $# -eq 1 ] || { echo "FAIL usage: toolchoice.sh OUTDIR"; exit 1; }
cd "$(dirname "$0")/../.."
out=$1; mkdir -p "$out"
engine=${ENGINE:-.work/ailab/engine-seqs32}; pack=${PACK:-.work/ailab/pack-kq}
server=serve/target/release/baro-serve; port=18434; pid=""
stop() { [ -z "$pid" ] && return 0; kill -- -"$pid" 2>/dev/null || :; for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done; kill -9 -- -"$pid" 2>/dev/null || :; pid=""; }
trap stop EXIT
BARO_SPEC=0 setsid "$server" --engine "$engine" --pack "$pack" --port "$port" --engine-env BARO_TMAX=20480 \
  --engine-env BARO_SPEC=0 --parallel 4 --kv-pool 1 > "$out/serve.log" 2>&1 & pid=$!
for _ in $(seq 600); do curl -sf "http://127.0.0.1:$port/health" | grep -q '"ok"' && break; kill -0 "$pid" 2>/dev/null || { echo "FAIL start"; exit 1; }; sleep 0.5; done
ask() {  # name choice-json
  jq --argjson c "$2" '.tool_choice = $c' bench/ailab/states/s07.json > "$out/$1.req.json"
  curl -s -o "$out/$1.json" -w '%{http_code}' -H 'content-type: application/json' --data-binary @"$out/$1.req.json" "http://127.0.0.1:$port/v1/chat/completions"
}
r=0
c=$(ask none '"none"'); n=$(jq '.choices[0].message.tool_calls | length' "$out/none.json")
echo "none: http $c tool_calls $n content $(jq -c '.choices[0].message.content' "$out/none.json" | cut -c1-80)"; [ "$c" = 200 ] && [ "$n" = 0 ] || r=1
c=$(ask required '"required"'); n=$(jq '.choices[0].message.tool_calls | length' "$out/required.json")
echo "required: http $c tool_calls $n name $(jq -r '.choices[0].message.tool_calls[0].function.name' "$out/required.json")"; [ "$c" = 200 ] && [ "$n" = 1 ] || r=1
c=$(ask named '{"type":"function","function":{"name":"say"}}'); nm=$(jq -r '[.choices[0].message.tool_calls[].function.name] | join(",")' "$out/named.json")
echo "named say: http $c calls $nm args $(jq -r '.choices[0].message.tool_calls[0].function.arguments' "$out/named.json" | cut -c1-100)"; [ "$c" = 200 ] && [ "$nm" = say ] || r=1
c=$(ask unknown '{"type":"function","function":{"name":"fly"}}'); echo "unknown name: http $c"; [ "$c" = 400 ] || r=1
[ "$r" = 0 ] && echo "PASS toolchoice" || echo "FAIL toolchoice"
exit $r
