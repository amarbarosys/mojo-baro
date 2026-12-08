#!/usr/bin/env bash
# dw-gate.sh OUT: one-update gradient gate for the linalg dW path, inside one gpu-wait job.
# Default 1.59M build, seed 101: params after 0 updates (init) and after 1 update for base (tgemm dW,
# -D LAT_TGEMM_DW=1), new (linalg dW) and exact (new binary, exact=1: fp32 GEMMs, the reference).
# err(arm) = ||u_arm - u_exact|| / ||u_exact||, u = params after 1 update - init. Final accuracy after many updates
# is no gate: same-seed fp32 runs already drift 2-4% by update ~190 (chaos floor), base vs exact differed 13 pp.
# PASS: err(new) <= 1.5 * err(base) + 1e-3 (same bf16 operands, only summation order differs).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; W=$(cd "$(dirname "$0")/../.." && pwd)/.work
mkdir -p "$O"/{init,base,new,exact}
k="lr=3e-3 warmup=0 evaln=64"
NEW=${NEW:-$W/run_new}; BASE=${BASE:-$W/run_base}  # override for other shapes (NEW=.work/r64oX BASE=.work/r64oY)
"$NEW" text 0 256 101 "$O/init" 64 $k > "$O/init.log" 2>&1 || fail run init
"$BASE" text 1 256 101 "$O/base" 64 $k > "$O/base.log" 2>&1 || fail run base
"$NEW" text 1 256 101 "$O/new" 64 $k > "$O/new.log" 2>&1 || fail run new
"$NEW" text 1 256 101 "$O/exact" 64 $k exact=1 > "$O/exact.log" 2>&1 || fail run exact
for a in init base new exact; do [ -s "$O/$a/params.f32" ] || fail params "$a"; done
f() { od -An -v -f -w4 "$1" | tr -d ' '; }
paste <(f "$O/init/params.f32") <(f "$O/base/params.f32") <(f "$O/new/params.f32") <(f "$O/exact/params.f32") |
  awk '{ue=$4-$1; ub=$2-$1; un=$3-$1; se+=ue*ue; sb+=(ub-ue)^2; sn+=(un-ue)^2}
    END{eb=sqrt(sb/se); en=sqrt(sn/se); printf "one-update rel err vs exact: base %.5f new %.5f (n=%d)\n", eb, en, NR
        if (en > 1.5*eb + 1e-3) { print "FAIL dw-gate"; exit 1 } print "PASS dw-gate"}'
