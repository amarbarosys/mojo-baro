#!/usr/bin/env bash
# Rule collapse, round R1: lr, updates and capacity on rules 0,1,5, then a 100M step probe.
# Frozen before the run, seeds 110-112, mean accuracy on the soft chain, ladder baseline 71-75%:
#   P1 1.59M lr=3e-3 3000 updates >= 90% on 2 of 3 seeds.
#   P2 1.59M lr=1e-3 3000 updates >= 90% on 2 of 3 seeds.
#   P3 23.18M lr=1e-3 1000 updates >= 90% on 2 of 3 seeds.
#   P4 97M probe, D 1024, L 7, b=64: step under 500 ms, VRAM under 12 GB.
# About 7 GPU minutes. usage: gpu-wait run --timeout 600 -- bash miniagi/latent/r1.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
O=.work/spec/r1; A="short=1 nobot=1 hit=soft temp=0.5 warmup=50 decay=1"
arm() { # name binary lr steps
  for s in 110 111 112; do
    d=$O/$1/s$s; mkdir -p "$d"
    env LAT_RULES=0,1,5 "$2" text "$4" 256 $s "$d" 4096 lr=$3 horizon=$4 $A > "$d/log" 2>&1 || { echo "FAIL train $1 $s"; exit 1; }
    grep -q ' np ' "$d/log" || { echo "FAIL readback $1 $s"; exit 1; }
    echo "$1 $s lr=$3 steps=$4 $(grep RESULT "$d/log" | tail -1 | cut -d' ' -f4) $(grep -o 'train_sec [0-9.]*' "$d/log" | tail -1)"
  done
}
arm p1 .work/spec/run 3e-3 3000
arm p2 .work/spec/run 1e-3 3000
arm p3 .work/spec/run23 1e-3 1000
mkdir -p $O/p4
env LAT_RULES=0,1,5 .work/spec/run100 text 30 64 110 - 64 $A lr=1e-3 horizon=30 > $O/p4/log 2>&1 & p=$!
peak=0; while kill -0 $p 2>/dev/null; do v=$(sort -n /sys/class/drm/card*/device/mem_info_vram_used | tail -1); ((v>peak)) && peak=$v; sleep 0.5; done
wait $p || { echo "FAIL probe 100M"; exit 1; }
echo "p4 $(grep -o 'ms_per_step [0-9.]*' $O/p4/log | tail -1) peak_vram_bytes $peak np $(grep -o ' np [0-9]*' $O/p4/log | head -1)"
echo DONE
