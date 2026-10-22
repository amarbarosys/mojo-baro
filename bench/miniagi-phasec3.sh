#!/usr/bin/env bash
# Phase C entry 3 (prereg exchange/miniagi-latent-phasec-prereg-2026-10-09.md, entry 3). Run under gpu-wait --vram 20.
set -euo pipefail
cd $HOME/Projects/mojo/mojo-baro
O=.work/miniagi/phasec3; M=$HOME/Models/miniagi/latent-8hop-h8; R=$O/run
COM="short=1 nobot=1 lr=3e-3 warmup=50 decay=1 horizon=1000 every=50 evalfrom=700 evaln=4096 target=0.995 stop=1 hit=soft temp=0.5"
fails=()
gpu-wait list > $O/queue-before.txt 2>&1 || true
for sd in 110 111 112; do
  t0=$(date +%s%N)
  $R text 1000 256 $sd $M/seed$sd 4096 $COM > $O/s$sd.log 2>&1 || fails+=(s$sd)
  t1=$(date +%s%N)
  echo "s$sd outer_wall_ns $((t1 - t0))" >> $O/walls.log
done
gpu-wait list > $O/queue-after.txt 2>&1 || true
for sd in 101 102 103 104 105 106 110 111 112; do
  $R text 0 256 $sd - 4096 init=$M/seed$sd/params.f32 short=1 nobot=1 > $O/greedy-s$sd.log 2>&1 || fails+=(greedy$sd)
done
[ ${#fails[@]} -eq 0 ] || { echo "FAIL ${#fails[@]}/12 ${fails[*]}"; exit 1; }
echo "PASS phasec3 12/12 ran"
