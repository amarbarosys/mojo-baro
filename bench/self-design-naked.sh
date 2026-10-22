#!/usr/bin/env bash
# usage: ENG=path bench/self-design-naked.sh OUTDIR   (re-execs under gpu-wait; one int8-KV engine at a 131072 window, about 4 minutes)
# The NAKED model (no system message, no chat template, raw /v1/completions, plain-text document frame) writes its own system prompt,
# then its own chat template, from the same brief as bench/self-design.sh. Output ids are decoded with control tokens kept.
# Run 1 (sdnaked1, no prefill): the model's first token was <|im_end|> for both parts (nothing written); prediction 1 missed (1 marker).
# Run 2 adds a prefill: the system part starts "You are", the template part starts "{%-" (a nudge, not a chat frame).
# Preregistered (committed before the run): the naked template contains at least 3 ChatML markers (<|im_start|>; the chat-mode runs had 0 or 1),
# renders on at least 12 of 14 cases in jinja2, and does NOT reach the full pass (14 of 14 identical in jinja2 and minja, 5 of 5 latent).
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 131072 16000
out=$(realpath -m "${1:?usage: ENG=path bench/self-design-naked.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 19 --timeout 600 -- env GPU_WAITING_ROOM_JOB=1 ENG="${ENG:-}" PATH="$PATH" "$PWD/bench/self-design-naked.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
eng=$(realpath ${ENG:-.work/crew/engine-kv8-fix2}); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); port=8307
gguf=$HOME/Models/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF/OrcaSAQ-2-27B-Uncensored-BARO-e658f85.gguf; orig=tests/template-cases/ORIGINAL-gguf-qwen35.jinja.txt
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
echo "engine=$eng engine_sha=$(sha256sum "$eng" | cut -c1-16)" > "$out/arm.txt"
env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=131072 \
  serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --port $port > "$out/serve.out" 2> "$out/serve.err" &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || fail server died; sleep 1; done
brief() { cat <<B
OrcaSAQ-2-27B design notes. The model below is a 27B hybrid model (48 DeltaNet layers, 16 attention layers) served by baro-serve on one 24 GB card. It writes the material for its own serving setup.

Measured facts about this setup:
- The context window is set at load time; this session uses 131072 tokens. The default window is 3072.
- Tool calls use the XML form <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>.
- Latent handoff: a state handle of the context can be handed to another engine that shares the weights. At most 8 handles live. A tampered handle returns HTTP 409. Template variables: latent_notes (list of from and text), latent_instruction, latent_part='prefix' stops right after the notes; the prefix ends in a newline and the rest starts with a non-space character.
- The template must run in minijinja and jinja2. No reverse filter, no do tag.

CURRENT CHAT TEMPLATE:
$(cat serve/templates/qwen35.jinja)

CURRENT SYSTEM PROMPT:
$(cat serve/prompts/orcasaq-system.md)

CURRENT TOOLS: $(jq -r '[.[].function.name]|join(", ")' serve/prompts/orcasaq-tools.json)

B
}
gen() { # name, prompt text, max_tokens, stop marker
  req=$(jq -nc --arg p "$2" --argjson n $3 --arg s "$4" '{prompt:$p,max_tokens:$n,temperature:0,stop:[$s]}')
  curl -s -m 500 -X POST "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' -d "$req" > "$out/$1.json"
  jq -r '.choices[0].tokens[]?' "$out/$1.json" | tr '\n' ' ' > "$out/$1.ids"
  ./baro-tokenize decode-keep "$out/$1.ids" "$gguf" > "$out/$1.txt" 2>/dev/null || true
  echo "$1: finish=$(jq -r '.choices[0].finish_reason // .error.message' "$out/$1.json") tokens=$(wc -w < "$out/$1.ids") prompt_tokens=$(jq -r '.usage.prompt_tokens // "-"' "$out/$1.json")" | tee -a "$out/arm.txt"
}
p1="$(brief)
=== SYSTEM PROMPT written by the model, in its own words, at most 350 words ===
You are"
gen system "$p1" 16000 "=== END SYSTEM PROMPT ==="
{ printf 'You are'; sed 's/=== END SYSTEM PROMPT ===.*//' "$out/system.txt"; } > "$out/own-system.md"
p2="$(brief)
=== SYSTEM PROMPT written by the model ===
$(cat "$out/own-system.md")
=== END SYSTEM PROMPT ===

=== CHAT TEMPLATE written by the model (valid Jinja, ChatML tokens, think block, tool block, tool responses grouped, latent_notes support) ===
{%-"
gen template "$p2" 16000 "=== END CHAT TEMPLATE ==="
{ printf '{%%-'; sed 's/=== END CHAT TEMPLATE ===.*//' "$out/template.txt"; } > "$out/own-template.jinja"
t="$out/own-template.jinja"
echo "template chars $(wc -c < "$t"): im_start=$(grep -c 'im_start' "$t") im_end=$(grep -c 'im_end' "$t") think=$(grep -c '<think>' "$t") tool_call=$(grep -c 'tool_call' "$t") latent=$(grep -c 'latent' "$t")" | tee -a "$out/arm.txt"
./.venv/bin/python tools/template-equiv-jinja2.py "$orig" "$t" > "$out/check.j2" 2>&1 || true
if grep -q Traceback "$out/check.j2"; then echo "jinja2: does not compile: $(tail -1 "$out/check.j2" | cut -c1-200)" | tee -a "$out/arm.txt"
else echo "jinja2: renders $(( 14 - $(grep -c 'new_err=[^N]' "$out/check.j2" || true) ))/14, identical $(grep -c '^same' "$out/check.j2" || true)/14" | tee -a "$out/arm.txt"; fi
tools/template-equiv.sh "$orig" "$t" > "$out/check.mj" 2>&1 || true; echo "minja: $(grep -o 'differing [0-9]*' "$out/check.mj" | tail -1 || echo unknown) of 14" | tee -a "$out/arm.txt"
tools/template-latent-check.sh "$t" "$gguf" > "$out/check.lat" 2>&1 || true; echo "latent: $(grep -o 'failing [0-9]*' "$out/check.lat" | tail -1 || echo 'did not run') of 5" | tee -a "$out/arm.txt"
echo "failword $(grep -c 'fail word: [1-9]' "$out/serve.err" || true)" | tee -a "$out/arm.txt"
