#!/usr/bin/env bash
# usage: bench/maxctx-probe.sh OUTDIR   (re-execs under gpu-wait; one engine at a time, about 3 minutes)
# Preregistered (committed before the run): one int8-KV engine (33,280 B/token) loads and answers at BARO_TMAX up to 163840 with no
# GTT spill (gtt_used grows less than 1 GiB) and decode at least 40 tok/s; it fails or spills at 196608 and 262144 (the trained limit).
# Per size: load, VRAM and GTT read-back, kv pool bytes from the log, a short chat answer that must contain 391, fail word, tok/s.
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 32768 16000
out=$(realpath -m "${1:?usage: bench/maxctx-probe.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 19 --timeout 600 -- env GPU_WAITING_ROOM_JOB=1 SIZES="${SIZES:-32768 65536 98304 131072 163840 196608 262144}" PATH="$PATH" "$PWD/bench/maxctx-probe.sh" "$out"
fi
eng=$(realpath ${ENG:-.work/crew/engine-kv8}); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json); tpl=$(realpath serve/templates/qwen35.jinja); port=8303
card=/sys/class/drm/card1/device
vram() { echo $(( $(cat $card/mem_info_vram_used) >> 20 )); }; gtt() { echo $(( $(cat $card/mem_info_gtt_used) >> 20 )); }
echo "engine_sha=$(sha256sum "$eng" | cut -c1-16) sizes=$SIZES base_vram_mib=$(vram) base_gtt_mib=$(gtt)" > "$out/arm.txt"
printf '%-8s %-6s %-9s %-9s %-10s %-8s %-7s %s\n' tmax load vram_mib gtt_mib kv_pool_mb answer tok_s note | tee -a "$out/arm.txt"
for t in $SIZES; do
  [ "$(vram)" -lt 2560 ] || { echo "FAIL preflight: vram $(vram) MiB before $t"; exit 1; }
  g0=$(gtt); note=""; load=no; ans=-; ts=-
  env BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=$t BARO_VRAM_LOG=1 \
    serve/target/release/baro-serve --engine "$eng" --pack "$pack" --tokenizer "$tok" --chat-template-file "$tpl" --port $port > "$out/serve-$t.out" 2> "$out/serve-$t.err" &
  srv=$!
  for _ in $(seq 90); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { load=yes; break; }; kill -0 $srv 2>/dev/null || break; sleep 1; done
  if [ $load = yes ]; then
    r=$(curl -s -m 60 -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"What is 17 times 23? Reply with the number only."}],"max_tokens":16000,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' || true)
    echo "$r" > "$out/resp-$t.json"
    jq -r '.choices[0].message.content // ""' <<<"$r" | grep -q 391 && ans=391 || ans=WRONG
    sleep 1; ts=$(grep -o 'tok/s_gen: [0-9.]*' "$out/serve-$t.err" | tail -1 | grep -o '[0-9.]*$' | cut -c1-5 || true); [ -n "$ts" ] || ts=-
    v=$(vram); g=$(( $(gtt) - g0 ))
  else
    v=$(vram); g=$(( $(gtt) - g0 )); note="$(grep -m1 -i 'error\|out of memory\|failed\|exceed' "$out/serve-$t.err" | cut -c1-90)"
  fi
  fw=$(grep -c 'fail word: [1-9]' "$out/serve-$t.err" || true); [ "$fw" = 0 ] || note="$note FAILWORD"
  kv=$(grep -o 'kv pool bytes: [0-9]*' "$out/serve-$t.err" | head -1 | grep -o '[0-9]*$' || true); kvmb=$([ -n "$kv" ] && echo $(( kv / 1000000 )) || echo -)
  printf '%-8s %-6s %-9s %-9s %-10s %-8s %-7s %s\n' $t $load $v $g $kvmb $ans $ts "$note" | tee -a "$out/arm.txt"
  kill $srv 2>/dev/null || true; for _ in $(seq 30); do kill -0 $srv 2>/dev/null || break; sleep 1; done; kill -9 $srv 2>/dev/null || true; wait $srv 2>/dev/null || true
  for _ in $(seq 30); do [ "$(vram)" -lt 2000 ] && break; sleep 1; done
done
