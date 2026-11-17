#!/usr/bin/env bash
# opt-gate.sh OUT: LAT_OPT bits must not change the math. One update at the 63M shape, seed 101, for
# .work/r64o0 (all bits off) and each other .work/r64o<k>; PASS if params match bit for bit, else print rel err.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; W=$(cd "$(dirname "$0")/../.." && pwd)/.work
k="lr=3e-3 warmup=0 evaln=64"
for b in "$W"/r64o*; do
  n=$(basename "$b"); mkdir -p "$O/$n"
  "$b" text 1 256 101 "$O/$n" 64 $k > "$O/$n.log" 2>&1 || fail run "$n"
  [ -s "$O/$n/params.f32" ] || fail params "$n"
done
for b in "$W"/r64o*; do
  n=$(basename "$b"); [ "$n" = r64o0 ] && continue
  if cmp -s "$O/r64o0/params.f32" "$O/$n/params.f32"; then echo "$n identical"; else
    paste <(od -An -v -f -w4 "$O/r64o0/params.f32") <(od -An -v -f -w4 "$O/$n/params.f32") |
      awk -v n="$n" '{d=$2-$1; s+=d*d; t+=$1*$1} END{printf "%s rel diff %.3g\n", n, sqrt(s/t)}'
  fi
done
