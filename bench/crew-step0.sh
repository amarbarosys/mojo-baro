#!/usr/bin/env bash
# usage: LS="4 8 12" N=50 bench/crew-step0.sh OUTDIR   (re-execs under gpu-wait; one resident server, single model, no crew)
# Step 0 of bench/crew-prereg.md: score arm S per task length L; pick the L where S is 40 to 60 percent.
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k "${TMAXV:-24576}" "${MAXT:-16000}"
out=$1; mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority 0 --vram 22 --timeout ${TIMEOUT:-900} -- env GPU_WAITING_ROOM_JOB=1 LS="${LS:-4 8 12}" N="${N:-50}" TMAXV="${TMAXV:-24576}" MAXT="${MAXT:-16000}" HARD="${HARD:-}" PATH="$PATH" "$PWD/bench/crew-step0.sh" "$out"
fi
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 ))
[ "$used" -lt 2560 ] || { echo "FAIL preflight: vram_used ${used} MiB"; exit 1; }
port=8183
env BARO_MEGA=1 BARO_SPEC=1 BARO_EMBD_HOST=1 BARO_TMAX=${TMAXV:-24576} BARO_VRAM_LOG=1 \
  serve/target/release/baro-serve --engine .work/bake27/engine-lean --pack .work/bake27/verify3/pack \
  --tokenizer .work/crew/tok/tokenizer.json --port $port > "$out/server.log" 2>&1 &
srv=$!; trap 'kill $srv 2>/dev/null; wait 2>/dev/null; true' EXIT
for _ in $(seq 300); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || { echo "FAIL server: died"; tail -5 "$out/server.log"; exit 1; }; sleep 1; done
curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "FAIL server: no health"; exit 1; }
grep -m1 'tokenizer:' "$out/server.log" > "$out/arm.txt"; echo "LS=$LS N=$N engine=engine-lean spec=1 vram_mib=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 ))" >> "$out/arm.txt"
for L in $LS; do
  .work/crew_tasks "$L" "$N" 7 ${HARD:+$HARD} > "$out/tasks-L$L.json"
  ok=0; bad=0
  for i in $(seq 0 $((N-1))); do
    p=$(jq -r ".[$i].prompt" "$out/tasks-L$L.json"); e=$(jq -r ".[$i].expected" "$out/tasks-L$L.json")
    r=$(.work/baro-chat --url 127.0.0.1:$port --no-think --max-tokens ${MAXT:-16000} --temperature 0 -p "$p" 2>/dev/null) || { echo "FAIL chat: item $i L=$L"; exit 1; }
    printf '%s\n' "$r" > "$out/L$L-$i.txt"
    a=$(printf '%s' "$r" | grep -o 'ANSWER:[ ]*-\?[0-9]\+' | tail -1 | grep -o -- '-\?[0-9]\+$' || true)
    if [ "$a" = "$e" ]; then ok=$((ok+1)); else bad=$((bad+1)); fi
  done
  echo "L=$L correct $ok / $N" | tee -a "$out/arm.txt"
done
