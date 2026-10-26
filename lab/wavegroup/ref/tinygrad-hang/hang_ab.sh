#!/usr/bin/env bash
# interleaved A/B of tools/nt_hang_loop.py: one run per arm per cycle, so every arm meets the same hang window
# usage: tools/hang_ab.sh CYCLES OUT_DIR "ARM=ENV ..." ...   e.g. tools/hang_ab.sh 6 .work/nt-hang/ab "ctrl=" "hdp=HDP_FLUSH=1" "host=CMDBUF_HOST=1"
# a window counts only when the control arm hangs in it; env passes through (CNT, M, K, N, MOJO_GEMM)
set -euo pipefail
cd "$(dirname "$0")/.."
CYCLES=$1; OUT=$2; shift 2; ARMS=("$@")
mkdir -p "$OUT"
TSV=$OUT/runs.tsv
[ -f "$TSV" ] || printf 'time\tcycle\tarm\tresult\tload1\tgpu_before\tother_gpu_holders\n' > "$TSV"
for c in $(seq 1 "$CYCLES"); do
  for arm in "${ARMS[@]}"; do
    name=${arm%%=*}; envs=${arm#*=}
    t=$(date '+%F %T'); load=$(cut -d' ' -f1 /proc/loadavg); gpu0=$(gpu-wait gpu 2>&1 | head -1)
    # other processes on the render node (this run has not started, so all of them are someone else)
    holders=$(gpu-clients --seconds 1 --node /dev/dri/renderD128 2>&1 | grep -oP '^\s+pid=\d+ comm=\K\S+(?= (?!idle))' | sort -u | paste -sd, || true)
    log=$OUT/$name-c$c.log
    # shellcheck disable=SC2086
    if gpu-wait run --timeout 300 -- env PYTHONPATH=. DEV=AMD $envs python3 tools/nt_hang_loop.py > "$log" 2>&1; then res=OK
    else res=$(grep -hE '^FAIL|^broken' "$log" | tr '\n' ' ' | cut -c1-120); res=${res:-FAIL}; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$c" "$name" "$res" "$load" "$gpu0" "${holders:-none}" >> "$TSV"
    echo "cycle $c $name: $res"
  done
done
