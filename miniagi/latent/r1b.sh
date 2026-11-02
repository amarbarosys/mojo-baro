#!/usr/bin/env bash
# R1b: the 1.59M rule ladder at lr=1e-3 with a longer budget; R1 took 3 rules from 71-75% to 99.9%+ on 3000 updates.
# Frozen before the run, seeds 110-112, mean accuracy: 5 rules 6000 updates >= 95% on 2 of 3 seeds;
# 8 rules 12000 >= 90% on 2 of 3; 11 rules 12000 >= 85% on 2 of 3. Ladder baselines 23-75%, 11-13%, 8%.
# About 6 GPU minutes.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=.work/spec/r1b; A="short=1 nobot=1 hit=soft temp=0.5 warmup=50 decay=1"
arm() { # name rules steps
  for s in 110 111 112; do
    d=$O/$1/s$s; mkdir -p "$d"
    env LAT_RULES=$2 .work/spec/run text "$3" 256 $s "$d" 4096 lr=1e-3 horizon=$3 $A > "$d/log" 2>&1 || { echo "FAIL train $1 $s"; exit 1; }
    echo "$1 $s steps=$3 $(grep RESULT "$d/log" | tail -1 | cut -d' ' -f4-12)"
  done
}
arm r5 0,1,3,5,8 6000
arm r8 0,1,2,3,5,6,8,9 12000
arm r11 0,1,2,3,4,5,6,7,8,9,10 12000
echo DONE
