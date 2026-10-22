#!/usr/bin/env bash
# usage: bench/tier-mmap-check.sh ENGINE OUTDIR [REQ.jsonl]
# REQ = the 3-prompt token smoke (ids md5 92381a907c63) plus a 512-token prompt that takes the batched
# prefill path (stage_layer), compared between the arms.
# Memory + identity receipt for BARO_TIER_MMAP (lane P4): the same resident engine twice, MMAP=0 (pinned
# buffer filled by pread) then MMAP=1 (mmap + hipHostRegister), each from a COLD page cache for
# experts.bin (POSIX_FADV_DONTNEED), so "Cached after start" shows how many copies of the file sit in RAM.
# Per arm: engine sha256 and the tier mode line (P1 read-back), meminfo before / at ready / peak,
# /usr/bin/time wall + peak RSS, seconds to the ready line, tok/s_gen, GENERATED md5.
# Run under `gpu-wait run --vram 16 --timeout 900 -- bash bench/tier-mmap-check.sh ...`.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"; export LC_ALL=C
eng=$(realpath "$1"); out=$(realpath -m "$2"); req=$(realpath "${3:-exchange/receipts/p4-mmap/req4.jsonl}")
pack=${BARO_PACK:-$HOME/.cache/baro/qwen35moe-f2628b18234dbbb4/tier-e5c7fc0d}
[[ -x $eng && -f $req && -f $pack/experts.bin ]] || { echo "FAIL setup: engine, req or $pack/experts.bin missing"; exit 1; }
mkdir -p "$out"; : > "$out/summary.txt"
mi() { awk -v k="$1" '$1==k":" {print $2}' /proc/meminfo; }
for arm in 0 1; do
  log=$out/mmap$arm.log; mem=$out/mmap$arm.mem; tm=$out/mmap$arm.time
  dd if="$pack/experts.bin" iflag=nocache count=0 status=none
  cached0=$(mi Cached); anon0=$(mi AnonPages); avail0=$(mi MemAvailable)
  ( while :; do echo "$(mi Cached) $(mi AnonPages) $(mi MemAvailable) $(mi Unevictable)"; sleep 0.5; done ) > "$mem" 2>/dev/null & sp=$!
  t0=$(date +%s.%N)
  env BARO_PACK="$pack" BARO_SERVE=1 BARO_TMAX=8192 BARO_TIER=64 BARO_TIER_PINNED=1 BARO_TIER_MMAP=$arm \
    timeout 300 /usr/bin/time -f '%e s %M KB' -o "$tm" "$eng" < "$req" > "$log" 2>&1 &
  ep=$!
  while ! grep -q '"ready":true' "$log" 2>/dev/null; do
    kill -0 $ep 2>/dev/null || { kill $sp; echo "FAIL arm $arm: engine exited before ready, see $log"; exit 1; }
    sleep 0.1
  done
  ready_s=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  cached1=$(mi Cached); anon1=$(mi AnonPages); avail1=$(mi MemAvailable)
  wait $ep || { kill $sp; echo "FAIL arm $arm: engine rc $?, see $log"; exit 1; }
  kill $sp; wait $sp 2>/dev/null || true
  n=$(grep -c '"done": *true' "$log" || true)
  [[ $n == 4 ]] || { echo "FAIL arm $arm: $n of 4 requests done, see $log"; exit 1; }
  ids=$(grep ^GENERATED "$log" | head -3 | md5sum | cut -c1-12)
  idp=$(grep ^GENERATED "$log" | tail -1 | md5sum | cut -c1-12)
  peak=$(awk '{ if ($1>c) c=$1; if ($2>a) a=$2; if (m==""||$3<m) m=$3; if ($4>u) u=$4 } END { printf "cached_peak_GB %.1f anon_peak_GB %.1f memavail_min_GB %.1f unevictable_peak_GB %.1f", c/1048576, a/1048576, m/1048576, u/1048576 }' "$mem")
  {
    echo "arm BARO_TIER_MMAP=$arm engine $(sha256sum "$eng" | cut -c1-16)"
    grep -oE 'expert tier: cap.*slots [0-9]+ \.\. [0-9]+' "$log" | head -1
    grep -E '^expert tier: store (load|mmap)' "$log"
    echo "cached_GB before $(awk -v k=$cached0 'BEGIN{printf "%.1f",k/1048576}') at_ready $(awk -v k=$cached1 'BEGIN{printf "%.1f",k/1048576}')  anon_GB before $(awk -v k=$anon0 'BEGIN{printf "%.1f",k/1048576}') at_ready $(awk -v k=$anon1 'BEGIN{printf "%.1f",k/1048576}')  memavail_GB before $(awk -v k=$avail0 'BEGIN{printf "%.1f",k/1048576}') at_ready $(awk -v k=$avail1 'BEGIN{printf "%.1f",k/1048576}')"
    echo "$peak"
    echo "wall+peakRSS: $(cat "$tm")  ready_s $ready_s  tok/s_gen $(grep -oE 'tok/s_gen: [0-9.]+' "$log" | cut -d' ' -f2 | tr '\n' ' ') ids_md5 $ids prefill512_md5 $idp"
    echo
  } >> "$out/summary.txt"
done
cat "$out/summary.txt"
want=92381a907c63
[[ $(grep -c "ids_md5 $want" "$out/summary.txt") == 2 ]] || { echo "FAIL identity: both arms must give 3-prompt ids md5 $want"; exit 1; }
[[ $(grep -oE 'prefill512_md5 [0-9a-f]+' "$out/summary.txt" | sort -u | wc -l) == 1 ]] || { echo "FAIL identity: 512-token prefill prompt differs between arms"; exit 1; }
echo "PASS identity: 3-prompt smoke $want on both arms, 512-token prefill prompt equal across arms"
