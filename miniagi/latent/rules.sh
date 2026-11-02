#!/usr/bin/env bash
# One model holds several hop rules, chosen by a rule token. usage: rules.sh "0,3" OUTNAME [steps]
set -euo pipefail
cd "$(dirname "$0")/../.."
rs=$1; n=$2; st=${3:-1000}; O=.work/spec/$n; R=.work/spec/run; A="short=1 nobot=1 hit=soft temp=0.5"
for s in 110 111 112; do
  d=$O/s$s; mkdir -p $d
  env LAT_RULES=$rs $R text $st 256 $s $d 4096 lr=3e-3 warmup=50 decay=1 horizon=$st $A > $d/log 2>&1 || { echo "FAIL train $s"; exit 1; }
  echo "$s all $(grep RESULT $d/log | tail -1 | cut -d' ' -f4) $(grep -o 'train_sec [0-9.]*' $d/log | tail -1)"
  for r in ${rs//,/ }; do env LAT_RULES=$r $R text 0 256 $s - 4096 init=$d/params.f32 $A > $d/r$r 2>&1 || { echo "FAIL eval $s $r"; exit 1; }
    echo "$s r$r $(grep RESULT $d/r$r | tail -1 | cut -d' ' -f4)"; done
done
echo DONE
