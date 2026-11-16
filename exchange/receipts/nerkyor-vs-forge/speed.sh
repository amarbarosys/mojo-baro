#!/usr/bin/env bash
# S3 decode speed of model A on its q4 pack: one gpu-wait job, one binary (engine-k4, BARO_SLOTS=6 so k=4 fits), resident arms.
# usage: .work/nerkyor/speed.sh OUTDIR
#   pair 1 (REQ_SPEC=false): plain megakernel vs plain launch path       (BARO_SPEC=0)
#   pair 2 (REQ_SPEC=true):  MTP k=2 vs MTP k=4, launch path             (BARO_SPEC=1, BARO_SPEC_K)
# 20 mtp-prompts, 64 tokens each, BARO_TMAX=16384, BARO_EMBD_HOST=1 (the Turbo champion's run env). Arms are read back by bench/ab-resident.sh
# (BARO_MEGA, BARO_SPEC lines, fail word, vram/gtt/load per arm); acceptance per k is summed from the done lines. Self-queues under gpu-wait.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "${1:?usage: .work/nerkyor/speed.sh OUTDIR}")
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 22 --timed --timeout 1500 --label nerkyor-speed -- "$0" "$@"
fi
export LC_ALL=C
only=${2:-all}   # 'plain' runs the plain pair only (2nd argument, the gpu-wait re-exec drops env)
eng=.work/nerkyor/engine-k4; pack=.work/nerkyor/pack-q4
[ -x "$eng" ] && [ -s "$pack/index.txt" ] || { echo "FAIL setup: engine or pack missing"; exit 1; }
mkdir -p "$out"
echo "cost: 4 arm runs x (pack load ~30 s + 20 prompts x ~3 s) = about 6 min of card; load now $(cut -d' ' -f1 /proc/loadavg)"
common=(env BARO_PACK="$pack" BARO_TMAX=16384 SEQ=0 GEN=64 LOAD_START_MAX=12 PROMPTS='bench/mtp-prompts/p[0-9][0-9]-*.tokens')
set +e
"${common[@]}" REQ_SPEC=false bench/ab-resident.sh "$eng" "$out/plain" "BARO_EMBD_HOST=1 BARO_MEGA=1 BARO_SPEC=0" "BARO_EMBD_HOST=1 BARO_MEGA=0 BARO_SPEC=0" mega launch > "$out/plain.out" 2>&1
echo "rc plain pair: $?" | tee "$out/rc.txt"
[ "$only" = plain ] || "${common[@]}" REQ_SPEC=true bench/ab-resident.sh "$eng" "$out/spec" "BARO_EMBD_HOST=1 BARO_MEGA=0 BARO_SPEC=1 BARO_SPEC_K=2" "BARO_EMBD_HOST=1 BARO_MEGA=0 BARO_SPEC=1 BARO_SPEC_K=4" k2 k4 > "$out/spec.out" 2>&1
[ "$only" = plain ] || echo "rc spec pair: $?" | tee -a "$out/rc.txt"
set -e
for d in plain/mega plain/launch spec/k2 spec/k4; do
  log=$out/${d%/*}/${d#*/}.log
  [ -s "$log" ] || { echo "FAIL readback: no log $log"; continue; }
  nd=$(grep -c '"done": *true' "$log" || true); ns=$(grep -c '"done": *true.*"drafted"' "$log" || true)
  acc=$(grep -oE '"drafted":[0-9]+,"accepted":[0-9]+' "$log" | awk -F'[:,]' '{d+=$2; a+=$4} END {printf "drafted %d accepted %d rate %.3f", d, a, (d?a/d:0)}') || true
  echo "$d done=$nd with_drafted=$ns $acc $(grep -m1 -E '^spec k:' "$log") $(grep -m1 -E '^pack q4 trunk:' "$log")" | tee -a "$out/summary.txt"
done
tail -n 3 "$out/plain.out" "$out/spec.out" | tee -a "$out/summary.txt"
for p in plain $([ "$only" = plain ] || echo spec); do
  [ -s "$out/$p/results.txt" ] || { echo "FAIL speed: pair $p wrote no results.txt (see $out/$p.out); a non-zero rc with results present is an identity miss, read the table"; exit 1; }
done
echo "PASS speed $out"
