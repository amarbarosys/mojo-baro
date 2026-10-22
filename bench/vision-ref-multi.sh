#!/usr/bin/env bash
# Vision agreement gate, several images + one text control, one job (docs/vision.md).
#   gpu-wait run --vram 23 --timeout 1200 -- bash bench/vision-ref-multi.sh OUT_DIR IMAGE:STUB_DIR [IMAGE:STUB_DIR ...]
# STUB_DIR = a prior CPU run of bench/vision-smoke.sh (stub engine) on that image with the SAME
# PROMPT / TEXT_PROMPT / GEN as here: its requests.jsonl holds the exact prompt ids and .bemb path
# our server sends. Arm A: llama-server + mmproj (loaded once) answers every image and the text
# control, greedy; each answer is tokenized as the reference. Arm B: our engine (loaded once)
# is teacher-forced on each reference; "forced agreement: a / b" per request.
# Bar, frozen before the run: aggregate agreement over the image requests >= 90% PASS; 85 to 90
# BETWEEN (reported, no claim); under 85 FAIL. The text control is printed beside it: it is what
# the same two engines agree on with no image at all, the same-arm baseline P5b asked for.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"; export LC_ALL=C
out=$(realpath -m "${1:?usage: vision-ref-multi.sh OUT_DIR IMAGE:STUB_DIR ...}"); shift; mkdir -p "$out"
(($# >= 1)) || { echo "FAIL usage: no IMAGE:STUB_DIR pairs"; exit 2; }
L=${LLAMA_CPP:-$HOME/Projects/imports/llama.cpp/build/bin}
gguf=${BARO_TEXT_GGUF:-$HOME/Models/RegesCore-1.0-35/RegesCore-1.0-35B-UD-Q4_K_S-BARO-e340ee1.gguf}
mmproj=${BARO_MMPROJ:-$HOME/Models/RegesCore-1.0-35/mmproj-F16.gguf}
tpl=${TEMPLATE:-$HOME/Models/RegesCore-1.0-35/chat-templates/chat-template-original-fixed.jinja}
eng=${ENGINE:-$here/.work/vision/engine-moe}; pack=${PACK:-$here/.work/moe-ngram/pack}
cap=${BARO_IMAGE_MAX_TOKENS:-256}; gen=${GEN:-96}
P=${PROMPT:-"Describe this image in detail, in three sentences."}
T=${TEXT_PROMPT:-"Explain in three sentences why the sky is blue."}
imgs=(); stubs=()
for pair in "$@"; do
  img=$(realpath "${pair%%:*}"); sd=$(realpath "${pair#*:}")
  [[ -f $img && -s $sd/requests.jsonl ]] || { echo "FAIL setup: $pair (image or requests.jsonl missing)"; exit 1; }
  imgs+=("$img"); stubs+=("$sd")
done
for f in "$gguf" "$mmproj" "$tpl" "$eng" "$pack/pack.bin" "$L/llama-server"; do [[ -e $f ]] || { echo "FAIL setup: missing $f"; exit 1; }; done
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
echo "== arm A: llama-server + mmproj, ${#imgs[@]} images + text control, cap $cap, greedy $gen"
"$L/llama-server" -m "$gguf" --mmproj "$mmproj" --image-max-tokens "$cap" -ngl 99 -c 4096 --port "$port" --chat-template-file "$tpl" --temp 0 -np 1 > "$out/llama.log" 2>&1 &
lpid=$!; trap 'kill $lpid 2>/dev/null; wait $lpid 2>/dev/null || true' EXIT
for _ in $(seq 600); do curl -sf "localhost:$port/health" > /dev/null 2>&1 && break; kill -0 $lpid 2>/dev/null || { echo "FAIL llama-server exited, see $out/llama.log"; exit 1; }; sleep 1; done
curl -sf "localhost:$port/health" > /dev/null || { echo "FAIL llama-server: no /health in 600 s"; exit 1; }
ask() {  # $1 request json path, $2 label -> $out/$2.json + $out/$2.ref.json
  curl -sf "localhost:$port/v1/chat/completions" -H 'content-type: application/json' -d @"$1" > "$out/$2.json" || { echo "FAIL llama request $2"; tail -3 "$out/llama.log"; exit 1; }
  local ans; ans=$(jq -r '.choices[0].message.content' "$out/$2.json")
  jq -cn --arg c "$ans" '{content:$c, add_special:false}' | curl -sf "localhost:$port/tokenize" -H 'content-type: application/json' -d @- | jq -c '[.tokens[] | if type=="object" then .id else . end]' > "$out/$2.ref.json"
  echo "llama $2 ($(jq length "$out/$2.ref.json") ids, prompt $(jq .usage.prompt_tokens "$out/$2.json")): $ans"
}
for i in "${!imgs[@]}"; do
  mime=image/${imgs[$i]##*.}; [[ $mime == image/jpg ]] && mime=image/jpeg
  python3 - "${imgs[$i]}" "$mime" "$P" "$gen" "$out/img$i.req.json" <<'PY'
import base64, json, sys
img, mime, q, gen, out = sys.argv[1:6]
url = "data:%s;base64,%s" % (mime, base64.b64encode(open(img, "rb").read()).decode())
json.dump({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]}],
           "max_tokens": int(gen), "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, open(out, "w"))
PY
  ask "$out/img$i.req.json" "img$i"
done
jq -cn --arg t "$T" --argjson n "$gen" '{messages:[{role:"user",content:$t}], max_tokens:$n, temperature:0, chat_template_kwargs:{enable_thinking:false}}' > "$out/text.req.json"
ask "$out/text.req.json" text
kill $lpid; wait $lpid 2>/dev/null || true; trap - EXIT; sleep 3
echo "== arm B: our engine, one process, teacher-forced"
: > "$out/our-req.jsonl"
for i in "${!imgs[@]}"; do
  line=$(grep '"embeds"' "${stubs[$i]}/requests.jsonl" | tail -1); [[ -n $line ]] || { echo "FAIL setup: no embeds request in ${stubs[$i]}"; exit 1; }
  jq -c --argjson f "$(cat "$out/img$i.ref.json")" --argjson id "$((i + 1))" '.force = $f | .n = ($f | length) | .temperature = 0 | .id = $id' <<< "$line" >> "$out/our-req.jsonl"
done
tline=$(grep -v '"embeds"' "${stubs[0]}/requests.jsonl" | tail -1); [[ -n $tline ]] || { echo "FAIL setup: no text request in ${stubs[0]}"; exit 1; }
jq -c --argjson f "$(cat "$out/text.ref.json")" --argjson id "$(( ${#imgs[@]} + 1 ))" '.force = $f | .n = ($f | length) | .temperature = 0 | .id = $id' <<< "$tline" >> "$out/our-req.jsonl"
env BARO_PACK="$pack" BARO_TMAX=8192 BARO_SPEC=0 BARO_MEGA=0 BARO_PREFILL=1 BARO_SERVE=1 MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 \
  "$eng" < "$out/our-req.jsonl" > "$out/engine.log" 2>&1 || { echo "FAIL engine exit, see $out/engine.log"; exit 1; }
n_vis=$(grep -c 'vision: images 1' "$out/engine.log" || true); [[ $n_vis == "${#imgs[@]}" ]] || { echo "FAIL engine: $n_vis vision lines for ${#imgs[@]} images"; tail -5 "$out/engine.log"; exit 1; }
mapfile -t ag < <(grep -oE 'forced agreement: [0-9]+ / [0-9]+' "$out/engine.log")
[[ ${#ag[@]} == $(( ${#imgs[@]} + 1 )) ]] || { echo "FAIL engine: ${#ag[@]} agreement lines for $(( ${#imgs[@]} + 1 )) requests"; exit 1; }
A=0; B=0
for i in "${!imgs[@]}"; do a=$(cut -d' ' -f3 <<< "${ag[$i]}"); b=$(cut -d' ' -f5 <<< "${ag[$i]}"); A=$((A + a)); B=$((B + b)); echo "img$i $(basename "${imgs[$i]}"): $a / $b"; done
ta=$(cut -d' ' -f3 <<< "${ag[-1]}"); tb=$(cut -d' ' -f5 <<< "${ag[-1]}")
python3 - "$A" "$B" "$ta" "$tb" <<'PY'
import sys
A, B, ta, tb = map(int, sys.argv[1:5])
img = 100 * A / B; txt = 100 * ta / tb
print(f"images: forced agreement {A} / {B} = {img:.1f}%   text control: {ta} / {tb} = {txt:.1f}%")
verdict = "PASS" if img >= 90 else ("BETWEEN" if img >= 85 else "FAIL")
print(f"{verdict} vision-ref-multi (bar 90 PASS / 85 BETWEEN, images aggregate {img:.1f}%, text control {txt:.1f}%)")
sys.exit(0 if verdict == "PASS" else (3 if verdict == "BETWEEN" else 1))
PY
