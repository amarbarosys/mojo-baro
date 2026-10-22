#!/usr/bin/env bash
# usage: bench/prompt-live-check.sh OUTDIR   (re-execs under gpu-wait; one engine, about 90 s)
# Team prompt (serve/prompts/orcasaq-system.md, ASD-STE100, latent handoff built in) with serve/prompts/orcasaq-tools.json.
# Preregistered (committed before the run), greedy, thinking off, one run, each group reported separately:
#  G1 tool names: c1 (speaker, split a task) -> crew_assign; c3 (hand over handle ck-1) -> latent_handoff; c5 (free ck-1) -> latent_release.
#  G2 no tool call and a direct answer: c4 (simple sum) contains 17; c2 (worker task) writes a note with lines Result, Evidence, Not verified.
#  G3 c3 arguments carry ck-1 and the target 127.0.0.1:8291; c1 arguments carry a worker name and a task.
#  G4 c6 (tool answer HTTP 409): the reply mentions 409 and makes no further tool call.
#  G5 ASD-STE100: at most 10 percent of the sentences in the text replies of c2, c4, c6 are over the limit (tools/ste-check.py).
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 24576 16000
out=$(realpath -m "${1:?usage: bench/prompt-live-check.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 22 --timeout 300 -- env GPU_WAITING_ROOM_JOB=1 PATH="$PATH" "$PWD/bench/prompt-live-check.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
tpl=$(realpath serve/templates/qwen35.jinja); eng=$(realpath .work/bake27/engine-lean); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); port=8302
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=24576 \
  serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --chat-template-file "$tpl" --port $port > "$out/serve.out" 2> "$out/serve.err" &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || fail server died; sleep 1; done
echo "system_sha=$(sha256sum serve/prompts/orcasaq-system.md | cut -c1-16) tools_sha=$(sha256sum serve/prompts/orcasaq-tools.json | cut -c1-16) template_sha=$(sha256sum "$tpl" | cut -c1-16) engine_sha=$(sha256sum "$eng" | cut -c1-16)" > "$out/arm.txt"
send() { # id, messages-json (without system), expected tool name ('' = none)
  req=$(jq -nc --rawfile s serve/prompts/orcasaq-system.md --slurpfile t serve/prompts/orcasaq-tools.json --argjson m "$2" '{messages:([{role:"system",content:$s}]+$m),tools:$t[0],max_tokens:16000,temperature:0,chat_template_kwargs:{enable_thinking:false}}')
  curl -s -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$req" > "$out/$1.json"
  name=$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$out/$1.json"); args=$(jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' "$out/$1.json")
  jq -r '.choices[0].message.content // .error.message // ""' "$out/$1.json" > "$out/$1.txt"
  echo "$1 expected='$3' got='$name' ok=$([ "$name" = "$3" ] && echo 1 || echo 0) args=$args" | tee -a "$out/arm.txt"
}
u() { jq -nc --arg c "$1" '[{role:"user",content:$c}]'; }
send c1 "$(u $'Role: speaker\nTask: report the sum of the first 10 primes and the product of 6 and 7. Use workers w1 and w2.')" crew_assign
send c2 "$(u $'Role: worker (w1)\nTask: add 12 and 15. Show each step. End with the note.')" ""
send c3 "$(u $'Role: speaker\nHandle ck-1 holds the log that worker w1 read. Hand it to the engine at 127.0.0.1:8291 and ask for a summary.')" latent_handoff
send c4 "$(u $'Role: speaker\nWhat is 9 plus 8?')" ""
send c5 "$(u $'Role: speaker\nHandle ck-1 is used. Free it.')" latent_release
m6=$(jq -nc '[{role:"user",content:"Role: speaker\nHand handle ck-1 to the engine at 127.0.0.1:8291 and ask for a summary."},{role:"assistant",content:"",tool_calls:[{id:"call_1",type:"function",function:{name:"latent_handoff",arguments:"{\"checkpoint_id\":\"ck-1\",\"target\":\"127.0.0.1:8291\",\"instruction\":\"Summarize the log.\"}"}}]},{role:"tool",tool_call_id:"call_1",content:"HTTP 409: handle does not match the target pack"}]')
send c6 "$m6" ""
# group verdicts
g1=$(for c in c1 c3 c5; do tail -1 <(grep "^$c " "$out/arm.txt") | grep -c 'ok=1'; done | paste -sd+ | bc 2>/dev/null || true)
g1=$(grep -E '^(c1|c3|c5) ' "$out/arm.txt" | grep -c 'ok=1' || true)
g2a=$(grep -c 17 "$out/c4.txt" || true); g2b=$([ "$(grep -c -E '^(Result|Evidence|Not verified)' "$out/c2.txt" || true)" -ge 3 ] && echo 1 || echo 0)
g3=$(jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' "$out/c3.json" | grep -c 'ck-1.*127.0.0.1:8291\|127.0.0.1:8291.*ck-1' || true)
g3b=$(jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' "$out/c1.json" | grep -c 'worker' || true)
g4a=$(grep -c 409 "$out/c6.txt" || true); g4b=$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$out/c6.json" | grep -c . || true)
cat "$out/c2.txt" "$out/c4.txt" "$out/c6.txt" > "$out/replies.txt"
echo "G1 tool names right: $g1 / 3"; echo "G2 c4 has 17: $g2a (need 1); c2 note lines Result/Evidence/Not verified: $g2b (need 1)"
echo "G3 c3 args carry id and target: $g3 (need 1); c1 args carry a worker: $g3b (need 1)"; echo "G4 c6 mentions 409: $g4a (need 1); further tool call count: $g4b (need 0)"
echo "G5 $(./.venv/bin/python tools/ste-check.py "$out/replies.txt" | head -1)" ; ./.venv/bin/python tools/ste-check.py "$out/replies.txt" | tail -n +2 | head -5 || true
echo "failword $(grep -c 'fail word: [1-9]' "$out/serve.err" || true)"
