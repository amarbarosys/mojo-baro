#!/usr/bin/env bash
# opt-gate.sh OUT: LAT_OPT bits must not change the math. UPD updates (default 3: also exercises cross-step state such
# as the async upload slots) at the 63M shape, seed 101, for REF and each of BINS; PASS if params match REF bit for bit.
#   REF=r64oq524287 BINS="r64oX r64oY" miniagi/latent/opt-gate.sh OUT
# REF defaults to r64oq3670015 (current default build), UPD to 3, BINS to every other .work/r64o*. Since bit 32 (WMMA attention) the default
# builds differ from r64o0 numerically, so a new bit-exact bit is gated against the previous default build (REF).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; W=$(cd "$(dirname "$0")/../.." && pwd)/.work
REF=${REF:-r64oq3670015}; UPD=${UPD:-3}
k="lr=3e-3 warmup=0 evaln=64"
if [ -z "${BINS:-}" ]; then BINS=$(cd "$W" && ls -d r64o* | grep -vx "$REF" | tr '\n' ' '); fi
[ -x "$W/$REF" ] || fail ref "$W/$REF missing"
bad=0
for n in $REF $BINS; do
  [ -x "$W/$n" ] || fail bin "$W/$n missing"
  mkdir -p "$O/$n"
  "$W/$n" text "$UPD" 256 101 "$O/$n" 64 $k > "$O/$n.log" 2>&1 || fail run "$n"
  [ -s "$O/$n/params.f32" ] || fail params "$n"
done
for n in $BINS; do
  if cmp -s "$O/$REF/params.f32" "$O/$n/params.f32"; then echo "PASS $n identical to $REF"; else
    bad=1
    paste <(od -An -v -f -w4 "$O/$REF/params.f32") <(od -An -v -f -w4 "$O/$n/params.f32") |
      awk -v n="$n" '{d=$2-$1; s+=d*d; t+=$1*$1} END{printf "FAIL %s rel diff %.3g\n", n, sqrt(s/t)}'
  fi
done
exit $bad
