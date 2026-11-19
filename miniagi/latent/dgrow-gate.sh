#!/usr/bin/env bash
# dgrow-gate.sh OUT: seedling depth growth gate (dgrow=STEP:L0), ONE gpu-wait job of short runs, nothing else.
#   BASE = the same build from commit 7465685 (before dgrow), BIN = the build with dgrow. Checks:
#   (1) dgrow off leaves the updates untouched: params.f32 after 12 updates is byte-identical to BASE, no DGROW lines;
#   (2) dgrow=6:5 (L0 = L = 5) is the same run: params.f32 byte-identical to BASE;
#   (3) dgrow=6:2: the summed loss of the switch batch with 2 layers (before) and all 5 (after) is equal within 1e-4
#       (both printed on the "DGROW it 6 ... loss_from X loss_to Y" line);
#   (4) speed: STEADY ms/step of dgrow=20:2 and dgrow=20:5 (STEP = steps never switches, warm=5), both printed with their ratio;
#       the 2-layer run must be faster (expect about 0.45x of the layer part: embedding, head and loss are not scaled);
#   (5) planted: gmut=dgrow:3 leaves row 0 of wo of the inactive layer 3 at 0.5 after the switch; the loss comparison of (3)
#       must then FAIL (the check must catch it).
#   BIN=.work/latent63m/inv512 BASE=.work/latent63m/inv512-base TOK=.work/tokq miniagi/latent/dgrow-gate.sh .work/dgrowgate
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); BIN=${BIN:?}; BASE=${BASE:?}; TOK=${TOK:?}
[ -x "$R/$BIN" ] || [ -x "$BIN" ] || fail bin "$BIN missing"
[ -x "$R/$BASE" ] || [ -x "$BASE" ] || fail bin "$BASE missing"
mkdir -p "$O/base" "$O/off" "$O/same" "$O/d2" "$O/pl" "$O/s2" "$O/s5"
C="corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=512"
T="$C lr=3e-4 warmup=30 zinit=1 cool=0.2"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash -c "
  $BASE toks 12 32 1 $O/base 32 $T > $O/base.log 2>&1 &&
  $BIN toks 12 32 1 $O/off 32 $T > $O/off.log 2>&1 &&
  $BIN toks 12 32 1 $O/same 32 $T dgrow=6:5 > $O/same.log 2>&1 &&
  $BIN toks 12 32 1 $O/d2 32 $T dgrow=6:2 > $O/d2.log 2>&1 &&
  $BIN toks 12 32 1 $O/pl 32 $T dgrow=6:2 gmut=dgrow:3 > $O/pl.log 2>&1 &&
  $BIN toks 20 32 1 $O/s2 32 $T warm=5 dgrow=20:2 > $O/s2.log 2>&1 &&
  $BIN toks 20 32 1 $O/s5 32 $T warm=5 dgrow=20:5 > $O/s5.log 2>&1") || fail run "see $O/*.log"
cmp -s "$O/base/params.f32" "$O/off/params.f32" || fail identical "params differ from the build without dgrow"
! grep -q '^DGROW' "$O/off.log" || fail off "DGROW lines with dgrow off"
echo "(1) dgrow off: params byte-identical to BASE"
cmp -s "$O/base/params.f32" "$O/same/params.f32" || fail same "dgrow=6:5 (L0 = L) params differ from BASE"
echo "(2) dgrow=6:5: params byte-identical to BASE"
lcheck() {  # $1 log: the DGROW it line must exist and loss_from == loss_to within 1e-4
  awk '/^DGROW it/ {for (i = 1; i <= NF; i++) {if ($i == "loss_from") a = $(i + 1); if ($i == "loss_to") b = $(i + 1)}
         d = a - b; if (d < 0) d = -d; print "loss_from", a, "loss_to", b, "absdiff", d; ok = (d <= 1e-4); seen = 1}
       END {exit (seen && ok) ? 0 : 1}' "$1"
}
lcheck "$O/d2.log" || fail loss "the switch changed the loss (dgrow=6:2)"
echo "(3) dgrow=6:2: loss with 2 layers equals loss with all 5 at the switch"
a=$(awk '/^STEADY/ {print $3}' "$O/s2.log"); b=$(awk '/^STEADY/ {print $3}' "$O/s5.log")
[ -n "$a" ] && [ -n "$b" ] || fail steady "no STEADY line (see $O/s2.log, $O/s5.log)"
awk -v a="$a" -v b="$b" 'BEGIN {printf "STEADY ms/step L0=2 %s, L0=5 %s, ratio %.3f\n", a, b, a / b; exit (a < b) ? 0 : 1}' || fail speed "2 layers are not faster than 5"
echo "(4) 2 active layers run faster than 5"
if lcheck "$O/pl.log" > /dev/null; then fail planted "a nonzero wo in an inactive layer did not change the loss"; fi
grep -q '^DGROW planted' "$O/pl.log" || fail planted "the planted fault was not applied (no DGROW planted line)"
echo "(5) planted: a nonzero wo in an inactive layer changes the switch loss"
echo "PASS dgrow-gate"
