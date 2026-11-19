#!/usr/bin/env bash
# grad-gate.sh OUT: raw first-update gradients of BIN (bf16 WMMA path) vs the same binary with exact=1 (fp32 GEMMs),
# per tensor (embed, each layer's g1 wq wk wv wo g2 w1 w3 w2, final gain, pause), inside one gpu-wait job.
# A per-tensor gate: a global norm hides a wrong small tensor, and an Adam-update gate hides magnitude (u ~ g/|g|).
# PASS: every value finite and every tensor ||g - g_exact|| / ||g_exact|| <= TOL (default 0.05, the bf16 floor here).
# Self-test first (SELF=0 skips): planted faults x2, nan and one zeroed tensor must each FAIL.
#   BIN=.work/g256 miniagi/latent/grad-gate.sh OUT   (ARM=bytes EXTRA="corpus=F seq=S" for the byte arm)
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; W=$(cd "$(dirname "$0")/../.." && pwd)/.work
BIN=${BIN:-$W/run_new2}; TOL=${TOL:-0.05}; B=${B:-256}
[ -x "$BIN" ] || fail bin "$BIN missing"
mkdir -p "$O"
k="lr=3e-3 warmup=0"
run() { "$BIN" ${ARM:-text} 1 "$B" 101 - 64 $k ${EXTRA:-} gdump="$O/$1.f32" "${@:2}" > "$O/$1.log" 2>&1 || fail run "$1 (see $O/$1.log)"; [ -s "$O/$1.f32" ] || fail dump "$1"; }
run exact exact=1
run bf16
shape=$(grep -m1 '^params' "$O/bf16.log")
get() { echo "$shape" | awk -v k="$1" '{for(i=1;i<NF;i++) if($i==k){print $(i+1); exit}}'; }
D=$(get d); L=$(get layers); FF=$(get ff); V=$(get vocab); NP=$(get np)
cmpg() {  # cmpg FILE: per-tensor rel err vs exact; exit 1 on any nonfinite or rel err > TOL
  paste <(od -An -v -f -w4 "$O/exact.f32") <(od -An -v -f -w4 "$1") | awk -v D="$D" -v L="$L" -v FF="$FF" -v V="$V" -v NP="$NP" -v tol="$TOL" '
    BEGIN{ n=0; nm[n]="embed"; ln[n++]=V*D
      split("g1 wq wk wv wo g2 w1 w3 w2", t, " ")
      for(l=0;l<L;l++) for(j=1;j<=9;j++){ nm[n]="L" l "." t[j]; ln[n++]=(j==1||j==6)?D:((j<=5)?D*D:D*FF) }
      nm[n]="final_gain"; ln[n++]=D; s=0; for(i=0;i<n;i++) s+=ln[i]; nm[n]="pause"; ln[n++]=NP-s
      cur=0; left=ln[0] }
    { w=$1+0; g=$2+0; if ($2 !~ /^-?[0-9]/ || g!=g || g>1e30 || g<-1e30) bad++
      e[cur]+=(g-w)^2; r[cur]+=w*w; if(--left==0 && cur<n-1){cur++; left=ln[cur]} }
    END{ if (NR!=NP) { print "rows " NR " != np " NP; exit 1 } worst=0
      for(i=0;i<n;i++){ if(ln[i]==0) continue; q=(r[i]>0)?sqrt(e[i]/r[i]):sqrt(e[i]); if(q>worst){worst=q; wn=nm[i]} if(q>tol) printf "  over %s %.4g\n", nm[i], q }
      printf "nonfinite %d worst %s %.4g (tol %s, %d tensors)\n", bad, wn, worst, tol, n
      exit (bad>0 || worst>tol) }'
}
if [ "${SELF:-1}" = 1 ]; then
  wq=$((V * D + D))  # layer 0 wq offset
  for m in x2 nan "zero:$wq:$((D * D))"; do
    run "mut_${m%%:*}" gmut="$m"
    if cmpg "$O/mut_${m%%:*}.f32" > "$O/mut_${m%%:*}.cmp"; then fail self "planted fault $m passed the gate"; fi
    echo "self-test $m rejected: $(tail -1 "$O/mut_${m%%:*}.cmp")"
  done
fi
if cmpg "$O/bf16.f32"; then echo "PASS grad-gate $BIN"; else echo "FAIL grad-gate $BIN"; exit 1; fi
