#!/usr/bin/env bash
# usage: bench/self-repair.sh OUTDIR   (re-execs under gpu-wait; one int8-KV engine at a 131072 window, up to 3 repair rounds)
# The model repairs its own chat template from tool output only (jinja2, minja, latent split check); no hints from the operator.
# Preregistered (committed before the run): the template renders on at least 12 of 14 cases in jinja2 by round 2, and does NOT reach
# the full pass (14 of 14 identical to the GGUF template in jinja2 and minja, 5 of 5 latent) within 3 rounds. Greedy, thinking off.
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 131072 16000
out=$(realpath -m "${1:?usage: bench/self-repair.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 19 --timeout 720 -- env GPU_WAITING_ROOM_JOB=1 PATH="$PATH" "$PWD/bench/self-repair.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
eng=$(realpath .work/crew/engine-kv8); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); tpl=$(realpath serve/templates/qwen35.jinja); port=8305
gguf=$HOME/Models/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF/OrcaSAQ-2-27B-Uncensored-BARO-e658f85.gguf; orig=tests/template-cases/ORIGINAL-gguf-qwen35.jinja.txt
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=131072 \
  serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --chat-template-file "$tpl" --port $port > "$out/serve.out" 2> "$out/serve.err" &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || fail server died; sleep 1; done
echo "tmax=$(grep -o 'tmax: [0-9]*' "$out/serve.err" | head -1 | grep -o '[0-9]*$' || echo unread) start=selfdesign2/own-template.jinja" > "$out/arm.txt"
cp .work/crew/selfdesign2/own-template.jinja "$out/round0.jinja"
check() { # template file, prefix -> sets J2_OK J2_SAME MJ_DIFF LAT_FAIL FEEDBACK
  local t=$1 p=$2
  ./.venv/bin/python tools/template-equiv-jinja2.py "$orig" "$t" > "$p.j2" 2>&1 || true
  if grep -q Traceback "$p.j2"; then J2_OK=0; J2_SAME=0; j2e=$(tail -1 "$p.j2" | cut -c1-260)
  else J2_SAME=$(grep -c '^same' "$p.j2" || true); J2_OK=$(( 14 - $(grep -c 'new_err=[^N]' "$p.j2" || true) )); j2e=$(grep -m1 'new_err=[^N]' "$p.j2" | cut -c1-260 || true); fi
  tools/template-equiv.sh "$orig" "$t" > "$p.mj" 2>&1 || true
  MJ_DIFF=$(grep -o 'differing [0-9]*' "$p.mj" | tail -1 | grep -o '[0-9]*' || echo 14); mje=$(head -c 220 .work/template-equiv/01-user.new | head -1)
  tools/template-latent-check.sh "$t" "$gguf" > "$p.lat" 2>&1 || true
  LAT_FAIL=$(grep -o 'failing [0-9]*' "$p.lat" | tail -1 | grep -o '[0-9]*' || echo 5); late=$(grep -m2 -E '^FAIL|^ok' "$p.lat" | head -2 | cut -c1-200 | tr '\n' ' ' || true)
  FEEDBACK=$(printf 'jinja2 (reference engine): renders %s of 14 cases, identical to the GGUF template on %s of 14. Error: %s\nminja (Mojo engine): differs on %s of 14 cases. First case output: %s\nlatent split check: %s of 5 cases failing. %s' "$J2_OK" "$J2_SAME" "${j2e:-none}" "$MJ_DIFF" "$mje" "$LAT_FAIL" "$late")
}
for r in 0 1 2 3; do
  check "$out/round$r.jinja" "$out/round$r"
  echo "round $r: jinja2 renders $J2_OK/14 same $J2_SAME/14 | minja differing $MJ_DIFF/14 | latent failing $LAT_FAIL/5" | tee -a "$out/arm.txt"
  if [ "$J2_SAME" = 14 ] && [ "$MJ_DIFF" = 0 ] && [ "$LAT_FAIL" = 0 ]; then echo "PASS at round $r" | tee -a "$out/arm.txt"; break; fi
  [ $r = 3 ] && { echo "NOT REACHED in 3 repair rounds" | tee -a "$out/arm.txt"; break; }
  prompt=$(printf '<|im_start|>user\nYou are OrcaSAQ-2-27B. You wrote a chat template for your own serving setup and it fails checks. Fix it.\n\nRules the template must satisfy:\n- Valid in jinja2 and in minja (no unsupported tags or filters).\n- With no latent variables it must render byte for byte like the REFERENCE template below.\n- It must also support latent_notes (list of from and text), latent_instruction and latent_part (value prefix stops right after the notes; the prefix ends in one newline and the rest starts with a non-space character).\n\nREFERENCE TEMPLATE (GGUF):\n%s\n\nYOUR CURRENT TEMPLATE:\n%s\n\nTOOL OUTPUT FROM THE CHECKS:\n%s\n\nWrite the corrected full template. Output only the template inside <chat_template> and </chat_template> tags.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<chat_template>\n' "$(cat "$orig")" "$(cat "$out/round$r.jinja")" "$FEEDBACK")
  req=$(jq -nc --arg p "$prompt" '{prompt:$p,max_tokens:16000,temperature:0,stop:["</chat_template>"]}')
  curl -s -m 400 -X POST "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' -d "$req" > "$out/reply$((r+1)).json"
  jq -r '.choices[0].text // .error.message' "$out/reply$((r+1)).json" > "$out/round$((r+1)).jinja"
  echo "  reply $((r+1)): $(wc -c < "$out/round$((r+1)).jinja") chars finish=$(jq -r '.choices[0].finish_reason' "$out/reply$((r+1)).json") prompt_tokens=$(jq -r '.usage.prompt_tokens' "$out/reply$((r+1)).json")" | tee -a "$out/arm.txt"
done
echo "failword $(grep -c 'fail word: [1-9]' "$out/serve.err" || true)" | tee -a "$out/arm.txt"
