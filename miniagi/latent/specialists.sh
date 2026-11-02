#!/usr/bin/env bash
# Ten specialists on one frozen base: layer 1 and final norm train per hop rule. PASS needs frozen bytes unchanged.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=.work/spec; R=$O/run; CK=$HOME/Models/miniagi/latent-8hop-h8; A="short=1 nobot=1 hit=soft temp=0.5"
T="lr=3e-3 warmup=50 decay=1 horizon=1000 $A"
: > $O/res.tsv
acc() { grep -E '^RESULT|RESULT' "$1" | tail -1; }
for s in 110 111 112; do
  for t in 1 2 3 4 5 6 7 8 9 10; do
    d=$O/s$s-t$t; mkdir -p $d
    env LAT_TASK=$t $R text 1000 256 $s $d 4096 init=$CK/seed$s/params.f32 freeze=1 wd=0 $T > $d/log 2>&1 || { echo "FAIL spec $s $t"; exit 1; }
    python3 -I -c "
import sys;a=open('$CK/seed$s/params.f32','rb').read();b=open('$d/params.f32','rb').read()
F=(32*256+0);n=[i for i in range(0,len(a),4) if a[i:i+4]!=b[i:i+4]];print('frozen_prefix_bytes',n[0] if n else -1,len(a))" >> $d/log
    [ "$(grep frozen_prefix $d/log | cut -d' ' -f2)" -gt 1000000 ] || { echo "FAIL frozen $s $t"; exit 1; }
    o=$(( t % 10 + 1 ))
    env LAT_TASK=$o $R text 0 256 $s - 4096 init=$d/params.f32 $A > $d/cross 2>&1 || { echo "FAIL cross $s $t"; exit 1; }
    printf '%s\t%s\tspec\t%s\n%s\t%s\tcross\t%s\n' $s $t "$(acc $d/log)" $s $t "$(acc $d/cross)" >> $O/res.tsv
  done
  d=$O/s$s-scratch; mkdir -p $d; env LAT_TASK=3 $R text 1000 256 $s $d 4096 $T > $d/log 2>&1 || { echo "FAIL scratch $s"; exit 1; }
  printf '%s\t3\tscratch\t%s\n' $s "$(acc $d/log)" >> $O/res.tsv
done
echo DONE
