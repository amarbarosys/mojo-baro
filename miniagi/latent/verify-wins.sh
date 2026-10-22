#!/usr/bin/env bash
# Re-verify the lane's claims. CPU prep + one GPU job: parity (dcheck small+cert), eval-only re-score of the six
# Phase C checkpoints vs their result.json, rerun determinism, one outer-clocked timed run, test_gemm. Run under gpu-wait.
set -euo pipefail
cd "$(dirname "$0")/../.."
W=.work/miniagi/verify; mkdir -p $W
CK=$HOME/Models/miniagi/latent-8hop-h8
R=exchange/receipts/miniagi-latent
fail=()
DCHECK_CASES="small cert" bash miniagi/latent/dcheck.sh > $W/dcheck.log 2>&1 || fail+=(dcheck)
tail -1 $W/dcheck.log
for s in 101 102 103 104 105 106; do
  d=phasec; [ $s -ge 104 ] && d=phasec2
  want=$(python3 -c "import json;print(json.load(open('$R/$d/s$s-result.json'))['acc'])")
  $W/run text 0 256 $s - 4096 init=$CK/seed$s/params.f32 short=1 nobot=1 hit=soft temp=0.5 > $W/eval-s$s.log 2>&1 || { fail+=(eval-s$s); echo "FAIL eval-s$s: $W/eval-s$s.log"; continue; }
  got=$(grep -o "RESULT text acc [0-9.]*" $W/eval-s$s.log | awk '{print $4}')
  echo "s$s receipt $want re-eval $got"
  [ "$got" = "$want" ] || fail+=(eval-s$s)
done
for i in 1 2; do $W/run text 60 256 101 - 512 short=1 nobot=1 lr=3e-3 warmup=50 > $W/det-$i.log 2>&1; done
cmp -s <(grep -v -i -E "ms|wall|s/step" $W/det-1.log) <(grep -v -i -E "ms|wall|s/step" $W/det-2.log) && echo "determinism: rerun identical" || { fail+=(determinism); echo "FAIL determinism: diff $W/det-{1,2}.log"; }
t0=$(date +%s%N)
$W/run text 1000 256 107 $W/s107 4096 short=1 nobot=1 lr=3e-3 warmup=50 decay=1 horizon=1000 every=50 evalfrom=700 evaln=4096 target=0.995 stop=1 hit=soft temp=0.5 > $W/timed-s107.log 2>&1 || fail+=(timed)
t1=$(date +%s%N)
echo "timed s107 outer_wall_ns $((t1 - t0)) $(grep -o 'RESULT text acc [0-9.]*' $W/timed-s107.log)"
$W/test_gemm > $W/test_gemm.log 2>&1 && ! grep -q '^FAIL' $W/test_gemm.log && echo "test_gemm PASS" || { fail+=(test_gemm); echo "FAIL test_gemm: $W/test_gemm.log"; }
[ ${#fail[@]} -eq 0 ] && echo PASS || { echo "FAIL ${#fail[@]} ${fail[*]}"; exit 1; }
