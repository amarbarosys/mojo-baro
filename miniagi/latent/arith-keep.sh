#!/usr/bin/env bash
# Keep old shapes while adding a new one. Uses the bases of arith-adapt.sh. Scratch hits: 250, 350, 350 updates.
# Arm rehearse: init=base, all three families mixed, 1500 updates. Arm frozen: init=base, new family only, freeze=1, wd=0;
# embedding and layer 0 byte-frozen, layer 1 and norm are the per-shape adapter, the base file is the old skill.
# Frozen before the run, median of seeds 110-112:
#   R1 rehearse: new family 90% in at most half the scratch updates, on 2 of 3 folds.
#   R2 rehearse: both old families at least 90% at the end, on 2 of 3 folds.
#   F1 frozen: new family 90% in at most half the scratch updates, on 2 of 3 folds.
# About 4 GPU minutes.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=.work/spec/arith; O=.work/spec/arith-adapt
K="lr=1e-3 warmup=50 decay=1 n=5 S=40 every=50 evaln=512 neval=2048 test=0,1,2"
for s in 110 111 112; do for f in 0 1 2; do
  b=$O/out$f-s$s/base/params.f32; [ -s $b ] || { echo "FAIL base $f $s"; exit 1; }
  d=$O/out$f-s$s/rehearse; mkdir -p $d
  $R cot 1500 256 $s - fams=0,1,2 init=$b $K > $d/log 2>&1 || { echo "FAIL rehearse $f $s"; exit 1; }
  d=$O/out$f-s$s/frozen; mkdir -p $d
  $R cot 1500 256 $s - fams=$f init=$b freeze=1 wd=0 $K > $d/log 2>&1 || { echo "FAIL frozen $f $s"; exit 1; }
done; done
echo DONE
