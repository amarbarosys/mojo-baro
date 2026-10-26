#!/usr/bin/env bash
# usage: bench/kq-mmq-ab.sh ENGINE PACK OUTDIR [LEN] [REPS]   (default 1024, 3)
# Run 10 same-job A/B (bench/llama-stint-protocol.md): BARO_KQ_MMQ=1 (K-quant decode in the LDS GEMM's B staging) against
# BARO_KQ_MMQ=0 (run 9's f16 scratch round trip), interleaved, BARO_PROFILE=1, one gpu-wait job alone on the card.
# Read-back per log: TMAX, pack kq trunk, the route line, prefill rows = LEN - 1. Prints per-arm prefill_s and the
# median ratio dequant/mmq (> 1 = the new route is faster).
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$1 pack=$2 out=$3; n=${4:-1024}; reps=${5:-3}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 22 --timeout 1500 -- "$0" "$@"
fi
mkdir -p "$out"
p=bench/prefill-prompts/p$(printf '%04d' "$n").tokens
[ -f "$p" ] || { echo "FAIL ab: no prompt file $p"; exit 1; }
tmax=$(( n + 1024 > 16384 ? n + 1024 : 16384 ))
echo "engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack len=$n reps=$reps load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee "$out/arm.txt"
: > "$out/runs.txt"
run() { # arm rep
  local arm=$1 r=$2 log=$out/$1-$2.log route s
  route=mmq; [ "$arm" = 1 ] || route=dequant
  env BARO_KQ_MMQ="$arm" BARO_PROFILE=1 BARO_PACK="$pack" BARO_SPEC=0 BARO_TMAX=$tmax BARO_PROMPT="$p" "$eng" > "$log" 2>&1 || { echo "FAIL $log: engine exit"; tail -3 "$log"; exit 1; }
  grep -q "TMAX: $tmax " "$log" || { echo "FAIL $log: TMAX read-back"; exit 1; }
  grep -q "pack kq trunk: True  kq prefill route: $route" "$log" || { echo "FAIL $log: route read-back ($route)"; exit 1; }
  grep -q " prefill rows: $((n - 1)) " "$log" || { echo "FAIL $log: prefill rows read-back"; exit 1; }
  s=$(grep -oE 'prefill_s: [0-9.]+' "$log" | head -1 | awk '{print $2}')
  [ -n "$s" ] || { echo "FAIL $log: no prefill_s"; exit 1; }
  echo "$route $r $s $(grep -oE 'gemm_s [0-9.]+' "$log" | head -1 | awk '{print $2}') $(grep -oE 'chunk_s [0-9.]+' "$log" | head -1 | awk '{print $2}')" | tee -a "$out/runs.txt"
}
for r in $(seq "$reps"); do run 1 "$r"; run 0 "$r"; done
awk '{ v[$1][++c[$1]] = $3 } END {
  for (a in v) { n = asort(v[a], s); med[a] = (n % 2) ? s[(n + 1) / 2] : (s[n / 2] + s[n / 2 + 1]) / 2 }
  printf "mmq median %.3f s  dequant median %.3f s  dequant/mmq %.3fx\n", med["mmq"], med["dequant"], med["dequant"] / med["mmq"] }' "$out/runs.txt" | tee "$out/summary.txt"
