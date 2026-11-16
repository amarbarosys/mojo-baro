#!/usr/bin/env bash
# S3 arm B: Forge-1 E2B F16 plain decode, one resident engine process, 20 prompts x 64 tokens (the gemma4-port lane's engine, pack and token ids).
# usage: .work/nerkyor/speed-b.sh OUTDIR
#   Engine = lane-gemma4-port's .work/gemma4/engine (serve/gemma4.mojo, not merged to main when this ran); prompt ids = the lane's
#   Gemma-tokenized bench/mtp-prompts (.work/gemma4/m3-a/pNN-*.ids, one id per line). Greedy, spec off. Self-queues under gpu-wait.
#   Read-back: the ready line must say tmax >= 16384 and every request must end with a done line (n = 64).
set -euo pipefail
G=/home/mario/Projects/mojo/mojo-baro-lanes/gemma4-port
out=$(realpath -m "${1:?usage: .work/nerkyor/speed-b.sh OUTDIR}")
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 12 --timed --timeout 600 --label nerkyor-speed-b -- "$0" "$@"
fi
export LC_ALL=C
eng=$G/.work/gemma4/engine; pack=$G/.work/gemma4/pack
[ -x "$eng" ] && [ -s "$pack/index.txt" ] || { echo "FAIL setup: gemma4 engine or pack missing"; exit 1; }
awk '{exit !($1 <= 12)}' /proc/loadavg || { echo "FAIL load: 1-min load $(cut -d' ' -f1 /proc/loadavg) > 12, timed run refused"; exit 1; }
mkdir -p "$out"; : > "$out/req.jsonl"; i=0
for f in $G/.work/gemma4/m3-a/p[0-9][0-9]-*.ids; do
  i=$((i+1)); printf '{"id":%d,"prompt":[%s],"n":64,"spec":false}\n' "$i" "$(tr -s ' \n' ',,' < "$f" | sed 's/,$//')" >> "$out/req.jsonl"
done
[ "$i" -eq 20 ] || { echo "FAIL setup: $i prompts, want 20"; exit 1; }
echo "engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack lane_head=$(git -C $G rev-parse --short HEAD) prompts=$i load=$(cut -d' ' -f1 /proc/loadavg)" | tee "$out/arm.txt"
echo "cost: one pack load (9.3 GB) + 20 x 64 tokens at ~118 tok/s = about 1 min of card"
env BARO_SERVE=1 BARO_TMAX=16384 BARO_PACK="$pack" "$eng" < "$out/req.jsonl" > "$out/engine.log" 2> "$out/engine.err" \
  || { echo "FAIL engine: exit $?, see $out/engine.log"; exit 1; }
grep -q '"ready":true' "$out/engine.log" || { echo "FAIL readback: no ready line"; exit 1; }
tm=$(grep -m1 -oE '"tmax":[0-9]+' "$out/engine.log" | cut -d: -f2)
[ "${tm:-0}" -ge 16384 ] || { echo "FAIL readback: ready tmax=$tm < 16384"; exit 1; }
nd=$(grep -c '"done": *true' "$out/engine.log" || true)
[ "$nd" -eq 20 ] || { echo "FAIL void: $nd of 20 requests done, see $out/engine.log"; exit 1; }
grep -oE '"tok_s":[0-9.]+' "$out/engine.log" | cut -d: -f2 > "$out/toks.txt"
sort -g "$out/toks.txt" | awk '{v[NR]=$1} END{m=(NR%2)?v[(NR+1)/2]:(v[NR/2]+v[NR/2+1])/2; printf "B plain median %.2f tok/s_gen min %.2f max %.2f over %d prompts (ready tmax %d)\n", m, v[1], v[NR], NR, '"$tm"'}' | tee "$out/summary.txt"
echo "PASS speed-b $out"
