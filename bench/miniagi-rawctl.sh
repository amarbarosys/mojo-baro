#!/usr/bin/env bash
# Matched raw-hidden Coconut control (prereg exchange/miniagi-rawctl-prereg-2026-10-10.md). Run under gpu-wait --vram 20.
# LR=1e-3 OUT=rawctl-lr1e3: lr follow-up (prereg exchange/miniagi-rawctl-lr-prereg-2026-10-10.md).
set -euo pipefail
cd $HOME/Projects/mojo/mojo-baro
LR=${LR:-3e-3}; O=.work/miniagi/${OUT:-rawctl}; R=.work/miniagi/phasec3/run; mkdir -p $O
fails=()
for sd in 110 111 112; do
  $R latent 6000 256 $sd - 4096 short=1 nobot=1 feed=raw lr=$LR warmup=50 decay=1 every=750 evaln=4096 > $O/s$sd.log 2>&1 || fails+=(s$sd)
done
[ ${#fails[@]} -eq 0 ] || { echo "FAIL ${#fails[@]}/3 ${fails[*]}"; exit 1; }
echo "PASS rawctl lr=$LR 3/3 ran"
