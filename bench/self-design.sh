#!/usr/bin/env bash
# usage: bench/self-design.sh OUTDIR   (re-execs under gpu-wait; one int8-KV engine at a 131072 window, about 3 minutes)
# The model writes its own system prompt and chat template from a brief (current template, prompt, tools, measured limits).
# Preregistered (committed before the run): its template renders without error on at least 12 of 14 cases in jinja2, is byte-identical
# to the GGUF template on at most 7 of 14, and passes the latent split check on at most 2 of 5. Greedy, thinking off, one run.
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 131072 16000
out=$(realpath -m "${1:?usage: bench/self-design.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 19 --timeout 420 -- env GPU_WAITING_ROOM_JOB=1 PATH="$PATH" "$PWD/bench/self-design.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
eng=$(realpath .work/crew/engine-kv8); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); tpl=$(realpath serve/templates/qwen35.jinja); port=8304
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=131072 BARO_VRAM_LOG=1 \
  serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --chat-template-file "$tpl" --port $port > "$out/serve.out" 2> "$out/serve.err" &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || fail server died; sleep 1; done
echo "tmax=$(grep -o 'tmax: [0-9]*' "$out/serve.err" | head -1 | grep -o '[0-9]*$' || echo unread) requested=131072" > "$out/arm.txt"; echo "vram_mib=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )) engine_sha=$(sha256sum "$eng" | cut -c1-16)" >> "$out/arm.txt"
brief() { cat <<B
You are OrcaSAQ-2-27B, a 27B hybrid model (48 DeltaNet layers, 16 attention layers) served by baro-serve on one 24 GB card. You will write material for your own serving setup.

Measured facts about this setup:
- Context window is set at load time; this session uses 131072 tokens. The default window is 3072.
- You write long step-by-step text unless the answer start is prefilled. You ignore format rules placed far from the answer.
- Tool calls use the XML form <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>. The server parses it into tool_calls.
- Latent handoff: a state handle (checkpoint) of the context can be handed to another engine that shares the weights, with f32 KV. At most 8 handles live. A tampered or mismatched handle returns HTTP 409. A handle moves about 224 MB. Template variables latent_notes (list of from and text), latent_instruction, latent_part='prefix' stop right after the notes. The prefix must end in a newline and the rest must start with a non-space character, so that ids(prefix)+ids(rest)==ids(full).
- The template must run in minijinja and jinja2. Do not use the reverse filter. Do not write A if cond else B where A must not be evaluated when cond is false.

CURRENT CHAT TEMPLATE:
$(cat serve/templates/qwen35.jinja)

CURRENT SYSTEM PROMPT:
$(cat serve/prompts/orcasaq-system.md)

CURRENT TOOLS (names): $(jq -r '[.[].function.name]|join(", ")' serve/prompts/orcasaq-tools.json)
B
}
ask() { # file, max_tokens, task text
  req=$(jq -nc --arg b "$(brief)" --arg t "$3" --argjson n $2 '{messages:[{role:"user",content:($b+"\n\nTASK:\n"+$t)}],max_tokens:$n,temperature:0,chat_template_kwargs:{enable_thinking:false}}')
  curl -s -m 300 -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$req" > "$out/$1.json"
  jq -r '.choices[0].message.content // .error.message' "$out/$1.json" > "$out/$1.txt"
  echo "$1: $(wc -c < "$out/$1.txt") chars, finish=$(jq -r '.choices[0].finish_reason' "$out/$1.json"), prompt_tokens=$(jq -r '.usage.prompt_tokens' "$out/$1.json")" | tee -a "$out/arm.txt"
}
ask system 16000 "Write your own system prompt. At most 350 words. Cover scope, working rules, latent handoff rules and reply style. Output only the prompt, inside <system_prompt> and </system_prompt> tags."
ask template 16000 "Write your own chat template as valid Jinja. Keep the ChatML tokens, the <think> block, the tool block and tool-call format, tool responses grouped into one user turn, and support for latent_notes, latent_instruction and latent_part as described. Output only the template, inside <chat_template> and </chat_template> tags."
sed -n '/<system_prompt>/,/<\/system_prompt>/p' "$out/system.txt" | sed '1s/.*<system_prompt>//; $s/<\/system_prompt>.*//' > "$out/own-system.md"
sed -n '/<chat_template>/,/<\/chat_template>/p' "$out/template.txt" | sed '1s/.*<chat_template>//; $s/<\/chat_template>.*//' > "$out/own-template.jinja"
echo "extracted: system $(wc -w < "$out/own-system.md") words, template $(wc -c < "$out/own-template.jinja") chars" | tee -a "$out/arm.txt"
echo "failword $(grep -c 'fail word: [1-9]' "$out/serve.err" || true)" | tee -a "$out/arm.txt"
