#!/usr/bin/env bash
# run tools/nt_hang_loop.py RUNS times and log the machine state around each run, so a hang window can be matched to a cause
# usage: tools/hang_window.sh [RUNS] [OUT_DIR]   (env passes through, e.g. MOJO_GEMM=0 CNT=1000)
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-30}; OUT=${2:-.work/nt-hang/window}; mkdir -p "$OUT"
TSV=$OUT/runs.tsv
[ -f "$TSV" ] || printf 'time\trun\tresult\tload1\tgpu_before\tgpu_after\tcpu_before\tother_gpu_holders\n' > "$TSV"
for i in $(seq 1 "$RUNS"); do
  t=$(date '+%F %T'); load=$(cut -d' ' -f1 /proc/loadavg)
  gpu0=$(gpu-wait gpu 2>&1 | head -1); cpu0=$(gpu-wait cpu 2>&1 | head -1)
  # other processes on the render node (this run has not started, so all of them are someone else)
  holders=$(gpu-clients --seconds 1 --node /dev/dri/renderD128 2>&1 | grep -oP '^\s+pid=\d+ comm=\K\S+(?= (?!idle))' | sort -u | paste -sd, || true)
  log=$OUT/run-$(date +%s)-$i.log
  if gpu-wait run --timeout 300 -- env PYTHONPATH=. DEV=AMD python3 tools/nt_hang_loop.py > "$log" 2>&1; then res=OK
  else res=$(grep -hE '^FAIL|^broken' "$log" | tr '\n' ' ' | cut -c1-120); res=${res:-FAIL}; fi
  gpu1=$(gpu-wait gpu 2>&1 | head -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$i" "$res" "$load" "$gpu0" "$gpu1" "$cpu0" "${holders:-none}" >> "$TSV"
  echo "run $i: $res (load $load)"
done
