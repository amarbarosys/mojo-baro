#!/usr/bin/env bash
# Serve a profile the way a user does (tools/baro serve --profile) and time decode at two
# context lengths: a short request (the client's own system message, ~40 tokens) and a long
# one (the persona chat template's own prompt, ~5.5k tokens), alternated REPS times each.
#
#   gpu-wait run --vram 22 --timeout 900 -- bench/serve-profile-smoke.sh regescore-fast OUT
#
# Reads back what the profile claims (the engine's knob lines, the MAX pool echo, tmax, the
# warm line) before any request; FAILs if a request errors or the resident pack spills to GTT.
# Env: PERSONA (chat template, default the pinned regescore persona), REPS (3), N (256 tokens).
set -euo pipefail
export BARO_NEURONS=0

here=$(cd "$(dirname "$0")/.." && pwd)
profile=${1:?usage: serve-profile-smoke.sh PROFILE OUT_DIR}
out=$(realpath -m "${2:?usage: serve-profile-smoke.sh PROFILE OUT_DIR}")
mkdir -p "$out"
gguf=$HOME/Models/RegesCore-1.0-35/RegesCore-1.0-35B-UD-Q4_K_S-BARO-e340ee1.gguf
persona=${PERSONA:-$here/.work/regescore-ab/persona-pin/persona-video.jinja}
[[ -s $persona ]] || { echo "FAIL setup: no persona template $persona (bench/regescore-persona-pin.sh)"; exit 1; }
card=$(grep -l . /sys/class/drm/card*/device/mem_info_vram_total | xargs -n1 dirname \
  | while read -r d; do echo "$(cat "$d/mem_info_vram_total") $d"; done | sort -n | tail -1 | cut -d' ' -f2)
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')

"$here/tools/baro" serve "$gguf" --profile "$profile" --port "$port" --chat-template-file "$persona" \
  > "$out/server.log" 2>&1 < /dev/null &
spid=$!
trap 'pkill -P $spid 2>/dev/null; kill $spid 2>/dev/null; wait $spid 2>/dev/null' EXIT
for _ in $(seq 900); do
  grep -qF "listening on http://127.0.0.1:$port" "$out/server.log" && curl -sf "localhost:$port/health" > /dev/null && break
  kill -0 $spid 2>/dev/null || { echo "FAIL serve: exited, see $out/server.log"; exit 1; }
  sleep 1
done
curl -sf "localhost:$port/health" > /dev/null || { echo "FAIL serve: no /health in 900 s, see $out/server.log"; exit 1; }
{ echo "profile $profile checkout $(git -C "$here" rev-parse --short HEAD)"
  grep -E "^profile: |engine: (BARO_PREFILL|BARO_MEGA|MODULAR_|expert tier)|limits Limits|^warm: " "$out/server.log" | cut -c1-240
  echo "gtt_used $(( $(cat "$card/mem_info_gtt_used") >> 20 )) MiB vram_used $(( $(cat "$card/mem_info_vram_used") >> 20 )) MiB after warm"
} > "$out/arm.txt"
grep -q "engine: MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT:" "$out/arm.txt" || { echo "FAIL readback: no MAX pool echo"; exit 1; }

q="Write a Python function that returns the first 30 Fibonacci numbers, with a docstring and three unit tests."
ask() {  # $1 label, $2 messages JSON
  local r
  r=$(curl -sf "localhost:$port/v1/chat/completions" -H 'content-type: application/json' -d "{\"messages\": $2,
      \"max_tokens\": ${N:-256}, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}}") \
    || { echo "FAIL request $1: see $out/server.log"; exit 1; }
  jq -r --arg l "$1" '[$l, .usage.prompt_tokens, (.usage.baro.cached_tokens // 0), .usage.completion_tokens,
    .timings.prefill_s, .timings.decode_s, .timings.tok_s_gen] | @tsv' <<<"$r" | tee -a "$out/requests.tsv"
}
printf 'ctx\tprompt\tcached\tgen\tprefill_s\tdecode_s\ttok_s\n' > "$out/requests.tsv"
for _ in $(seq "${REPS:-3}"); do
  ask short "[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"$q\"}]"
  ask long "[{\"role\":\"user\",\"content\":\"$q\"}]"
done
g=$(( $(cat "$card/mem_info_gtt_used") >> 20 ))
echo "gtt_used $g MiB after requests" >> "$out/arm.txt"
if grep -qE "mega fail word: [1-9]" "$out/server.log"; then   # NOT-RESIDENT megakernel: garbage tokens
  echo "FAIL fail word: $(grep -m1 -oE 'mega fail word: [1-9].*' "$out/server.log"), timings INVALID"; exit 1
fi
grep -E "engine: mega barrier gen" "$out/server.log" | tail -1 >> "$out/arm.txt" || true
if ! grep -q "expert tier" "$out/arm.txt" && ((g > 4096)); then
  echo "FAIL spill: GTT $g MiB, the resident pack left VRAM; timings INVALID"; exit 1
fi
awk -F'\t' 'NR > 1 {n[$1]++; v[$1, n[$1]] = $7} END {for (c in n) {m = n[c]; for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++)
  if (v[c, j] < v[c, i]) {t = v[c, i]; v[c, i] = v[c, j]; v[c, j] = t}; printf "%s median tok/s %.1f over %d\n", c, v[c, int((m + 1) / 2)], m}}' \
  "$out/requests.tsv" | sort | tee -a "$out/arm.txt"
echo "PASS $profile -> $out"
