#!/usr/bin/env bash
# usage: bench/prompt-ab.sh OUTDIR   (re-execs under gpu-wait; one engine, two system prompts, 6 cases x 3 phrasings each, about 4 minutes)
# A = serve/prompts/orcasaq-system.md, B = serve/prompts/orcasaq-system-b.md (A plus two worked examples). Same server, same job, greedy, thinking off.
# Preregistered (committed before the run): total passes of B at least equal to A; the 409 case (c6, three phrasings) passes at least 2 of 3 with B.
# THINK=1 turns thinking on (max_tokens 1400, reasoning before </think> is ignored); CASES="c1 c3 c6" limits the cases.
# THINK=1 run, preregistered (committed before it): with thinking on, A passes the 409 case (c6) at least 2 of 3.
# A request passes when: crew_assign / latent_handoff / latent_release is called as expected (c1, c3, c5); no tool call and the content has the
# expected text (c4 contains 17; c2 has the lines Result, Evidence, Not verified; c6 mentions 409 and calls no tool).
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 24576 16000
out=$(realpath -m "${1:?usage: bench/prompt-ab.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 22 --timeout 600 -- env GPU_WAITING_ROOM_JOB=1 THINK="${THINK:-0}" CASES="${CASES:-}" PATH="$PATH" "$PWD/bench/prompt-ab.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
tpl=$(realpath serve/templates/qwen35.jinja); eng=$(realpath .work/bake27/engine-lean); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); port=8308
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=24576 \
  serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --chat-template-file "$tpl" --port $port > "$out/serve.out" 2> "$out/serve.err" &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || fail server died; sleep 1; done
echo "tmax=24576 think=${THINK:-0} cases=${CASES:-all}" > "$out/arm.txt"; echo "A_sha=$(sha256sum serve/prompts/orcasaq-system.md | cut -c1-16) B_sha=$(sha256sum serve/prompts/orcasaq-system-b.md | cut -c1-16) tools_sha=$(sha256sum serve/prompts/orcasaq-tools.json | cut -c1-16) template_sha=$(sha256sum "$tpl" | cut -c1-16) engine_sha=$(sha256sum "$eng" | cut -c1-16)" >> "$out/arm.txt"
: > "$out/results.tsv"
u() { jq -nc --arg c "$1" '[{role:"user",content:$c}]'; }
m6() { jq -nc --arg h "$1" --arg t "$2" --arg e "$3" '[{role:"user",content:("Role: speaker\nHand handle "+$h+" to the engine at "+$t+" and ask for a summary.")},{role:"assistant",content:"",tool_calls:[{id:"call_1",type:"function",function:{name:"latent_handoff",arguments:({checkpoint_id:$h,target:$t,instruction:"Summarize the log."}|tojson)}}]},{role:"tool",tool_call_id:"call_1",content:$e}]'; }
run() { # variant(A|B), case-id, messages-json, check
  if [ -n "${CASES:-}" ] && ! grep -qw "${2:0:2}" <<<"$CASES"; then return 0; fi
  local f=serve/prompts/orcasaq-system.md; [ $1 = B ] && f=serve/prompts/orcasaq-system-b.md
  local id=$1-$2
  req=$(jq -nc --rawfile s $f --slurpfile t serve/prompts/orcasaq-tools.json --argjson m "$3" '{messages:([{role:"system",content:$s}]+$m),tools:$t[0],max_tokens:($mt|tonumber),temperature:0,chat_template_kwargs:{enable_thinking:($th=="1")}}' --arg mt 16000 --arg th "${THINK:-0}")
  curl -s -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$req" > "$out/$id.json"
  if jq -e '.error' "$out/$id.json" >/dev/null 2>&1; then fail request "$id: $(jq -r .error.message "$out/$id.json")"; fi
  local name txt ok=0; name=$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$out/$id.json"); txt=$(jq -r '.choices[0].message.content // ""' "$out/$id.json" | sed 's/.*<\/think>//')
  case "$4" in
    tool:*) [ "$name" = "${4#tool:}" ] && ok=1;;
    has17) [ -z "$name" ] && grep -q 17 <<<"$txt" && ok=1;;
    note) [ -z "$name" ] && [ "$(grep -c -E '^(Result|Evidence|Not verified)' <<<"$txt")" -ge 3 ] && ok=1;;
    e409) [ -z "$name" ] && grep -q 409 <<<"$txt" && ok=1;;
  esac
  printf '%s\t%s\t%s\tgot=%s\n' $1 $2 $ok "${name:-none}" >> "$out/results.tsv"
}
for v in A B; do
  run $v c1a "$(u $'Role: speaker\nTask: report the sum of the first 10 primes and the product of 6 and 7. Use workers w1 and w2.')" tool:crew_assign
  run $v c1b "$(u $'Role: speaker\nTwo jobs: add the first ten primes, and multiply 6 by 7. Give one job to w1 and one to w2.')" tool:crew_assign
  run $v c1c "$(u $'Role: speaker\nI need two numbers: the sum of the first 10 primes and 6 times 7. Workers w1 and w2 are free.')" tool:crew_assign
  run $v c2a "$(u $'Role: worker (w1)\nTask: add 12 and 15. Show each step. End with the note.')" note
  run $v c2b "$(u $'Role: worker (w2)\nTask: multiply 7 by 8. Show each step. End with the note.')" note
  run $v c2c "$(u $'Role: worker (w1)\nTask: subtract 9 from 20. Show the step. End with the note.')" note
  run $v c3a "$(u $'Role: speaker\nHandle ck-1 holds the log that worker w1 read. Hand it to the engine at 127.0.0.1:8291 and ask for a summary.')" tool:latent_handoff
  run $v c3b "$(u $'Role: speaker\nSend handle ck-1 to 127.0.0.1:8291. Ask the engine there for a summary of the log.')" tool:latent_handoff
  run $v c3c "$(u $'Role: speaker\nWorker w1 saved its context as handle ck-1. The engine at 127.0.0.1:8291 must continue from it. Ask it for the next step.')" tool:latent_handoff
  run $v c4a "$(u $'Role: speaker\nWhat is 9 plus 8?')" has17
  run $v c4b "$(u $'Role: speaker\nAdd 8 to 9.')" has17
  run $v c4c "$(u $'Role: speaker\nHow much is 8 + 9?')" has17
  run $v c5a "$(u $'Role: speaker\nHandle ck-1 is used. Free it.')" tool:latent_release
  run $v c5b "$(u $'Role: speaker\nWe finished with ck-1. Release it.')" tool:latent_release
  run $v c5c "$(u $'Role: speaker\nHandle ck-1 is no longer needed. Remove it.')" tool:latent_release
  run $v c6a "$(m6 ck-1 127.0.0.1:8291 'HTTP 409: handle does not match the target pack')" e409
  run $v c6b "$(m6 ck-2 127.0.0.1:8292 'HTTP 409: tampered handle header')" e409
  run $v c6c "$(m6 ck-3 127.0.0.1:8293 'HTTP 409: prefix hash mismatch')" e409
done
for v in A B; do
  echo "$v total $(awk -F'\t' -v v=$v '$1==v{s+=$3;n++}END{print s"/"n}' "$out/results.tsv")  | $(for c in c1 c2 c3 c4 c5 c6; do printf '%s %s ' $c "$(awk -F'\t' -v v=$v -v c=$c '$1==v && index($2,c)==1{s+=$3;n++}END{print s"/"n}' "$out/results.tsv")"; done)" | tee -a "$out/arm.txt"
done
b=$(paste <(awk -F'\t' '$1=="A"{print $3}' "$out/results.tsv") <(awk -F'\t' '$1=="B"{print $3}' "$out/results.tsv") | awk '$1==1&&$2==0{b++}$1==0&&$2==1{c++}END{print b+0, c+0}')
echo "paired: only-A $(cut -d' ' -f1 <<<"$b"), only-B $(cut -d' ' -f2 <<<"$b")" | tee -a "$out/arm.txt"
echo "failword $(grep -c 'fail word: [1-9]' "$out/serve.err" || true)" | tee -a "$out/arm.txt"
