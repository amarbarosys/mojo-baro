#!/usr/bin/env bash
# R4: is an unseen rule learned faster than from scratch? Base trains on rules 0-3,5-9. Rules 4 (add family, seen) and
# 10 (xor family, seen) stay held out; their rule tokens are never trained in the base.
# Arms, same lr, same updates, seeds 110-112: adapt (init=base, only the new rule) vs scratch. Measure: hit_step at 90%.
# Frozen before the run: adapt needs at most half the scratch updates on both rules, on 2 of 3 seeds.
# Zero-update read of the base on the held-out rule is printed as the no-adapt floor. About 7 GPU minutes.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=.work/spec/r4; R=.work/spec/run; A="short=1 nobot=1 hit=soft temp=0.5"
K="lr=1e-3 warmup=50 decay=1 horizon=2000 every=25 evaln=1024 target=0.9 stop=1"
hit() { grep RESULT "$1" | tail -1 | grep -o 'hit_step [-0-9]*' | cut -d' ' -f2; }
for s in 110 111 112; do
  b=$O/base/s$s; mkdir -p $b
  env LAT_RULES=0,1,2,3,5,6,7,8,9 $R text 12000 256 $s $b 4096 lr=1e-3 warmup=50 decay=1 horizon=12000 $A > $b/log 2>&1 || { echo "FAIL base $s"; exit 1; }
  echo "base $s $(grep RESULT $b/log | tail -1 | cut -d' ' -f4)"
  for r in 4 10; do
    env LAT_RULES=$r $R text 0 256 $s - 4096 init=$b/params.f32 $A > $b/floor$r 2>&1 || { echo "FAIL floor $s $r"; exit 1; }
    for arm in adapt scratch; do
      d=$O/$arm/r$r-s$s; mkdir -p $d; I=""; [ $arm = adapt ] && I="init=$b/params.f32"
      env LAT_RULES=$r $R text 2000 256 $s - 4096 $I $K $A > $d/log 2>&1 || { echo "FAIL $arm $s $r"; exit 1; }
      echo "$s r$r $arm hit_step $(hit $d/log) acc $(grep RESULT $d/log | tail -1 | cut -d' ' -f4) floor $(grep RESULT $b/floor$r | tail -1 | cut -d' ' -f4)"
    done
  done
done
echo DONE
