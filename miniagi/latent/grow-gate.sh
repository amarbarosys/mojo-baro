#!/usr/bin/env bash
# grow-gate.sh OUT: mistake-seeded growth gate (grow=STEP:FROM:TO, gseed=E), ONE gpu-wait job of short runs, nothing else.
#   BASE = the same build from commit ff8a4f6 (before grow), BIN = the build with grow. Checks:
#   (1) grow off leaves the updates untouched: params.f32 after 12 updates is byte-identical to BASE, no GROW lines;
#   (2) gseed=0, grow=6:1408:2816: the summed loss of the switch batch at width FROM (before) and TO (after) is equal within 1e-4
#       (both printed on the "GROW it 6 ... loss_from X loss_to Y" line);
#   (3) gseed=0.01 (lr=0, so the switched weights stay in place): the readback of the new w2 rows of every layer has all 1408 rows
#       nonzero and equals 0.01 * E[target of the seed row] (maxerr 0; the line "GROW w2 check ... maxerr"); the seed rows are
#       the 1408 highest-CE rows of the switch batch (the "GROW tgt" line lists their targets);
#   (4) planted: gmut=grow:1500 leaves w2 row 1500 of layer 0 at 0.5 after the switch; the loss comparison of (2) must then FAIL
#       (the check must catch it), and so must a w2 check line whose maxerr is changed by hand.
#   BIN=.work/latent63m/inv512 BASE=.work/latent63m/inv512-base TOK=.work/tokq miniagi/latent/grow-gate.sh .work/growgate
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); BIN=${BIN:?}; BASE=${BASE:?}; TOK=${TOK:?}
[ -x "$R/$BIN" ] || [ -x "$BIN" ] || fail bin "$BIN missing"
[ -x "$R/$BASE" ] || [ -x "$BASE" ] || fail bin "$BASE missing"
mkdir -p "$O/base" "$O/off" "$O/g0" "$O/g1" "$O/pl"
C="corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=512"
T="$C lr=3e-4 warmup=30 zinit=1 cool=0.2"
G="$C lr=0 warmup=0 zinit=1"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash -c "
  $BASE toks 12 32 1 $O/base 32 $T > $O/base.log 2>&1 &&
  $BIN toks 12 32 1 $O/off 32 $T > $O/off.log 2>&1 &&
  $BIN toks 12 32 1 $O/g0 32 $T grow=6:1408:2816 gseed=0 > $O/g0.log 2>&1 &&
  $BIN toks 2 32 1 $O/g1 32 $G grow=1:1408:2816 gseed=0.01 > $O/g1.log 2>&1 &&
  $BIN toks 12 32 1 $O/pl 32 $T grow=6:1408:2816 gseed=0 gmut=grow:1500 > $O/pl.log 2>&1") || fail run "see $O/*.log"
cmp -s "$O/base/params.f32" "$O/off/params.f32" || fail identical "params differ from the build without grow"
! grep -q '^GROW' "$O/off.log" || fail off "GROW lines with grow off"
echo "(1) grow off: params byte-identical to BASE"
lcheck() {  # $1 log: the GROW it line must exist and loss_from == loss_to within 1e-4
  awk '/^GROW it/ {for (i = 1; i <= NF; i++) {if ($i == "loss_from") a = $(i + 1); if ($i == "loss_to") b = $(i + 1)}
         d = a - b; if (d < 0) d = -d; print "loss_from", a, "loss_to", b, "absdiff", d; ok = (d <= 1e-4); seen = 1}
       END {exit (seen && ok) ? 0 : 1}' "$1"
}
lcheck "$O/g0.log" || fail loss "the switch changed the loss (gseed=0)"
echo "(2) gseed=0: loss at width FROM equals loss at width TO"
wcheck() {  # $1 log: all 1408 new w2 rows nonzero in every layer's readback, equal to 0.01 * E[target]
  awk '/^GROW w2 check/ {for (i = 1; i <= NF; i++) {if ($i == "nonzero") nz = $(i + 1); if ($i == "maxerr") e = $(i + 1)}
         print "rows nonzero", nz, "of 1408, maxerr", e; ok = (nz == 1408 && e + 0 <= 1e-7); seen = 1}
       END {exit (seen && ok) ? 0 : 1}' "$1"
}
wcheck "$O/g1.log" || fail seed "new w2 rows are not 0.01 * E[target] (see $O/g1.log)"
[ "$(grep '^GROW tgt' "$O/g1.log" | tr ',' '\n' | wc -l)" = 1408 ] || fail tgt "GROW tgt does not list 1408 targets"
echo "(3) gseed=0.01: 1408 new w2 rows nonzero and equal to 0.01 * E[target]"
if lcheck "$O/pl.log" > /dev/null; then fail planted "a nonzero w2 row after the switch did not change the loss"; fi
sed -E '/^GROW w2 check/s/maxerr [0-9.e+-]+/maxerr 0.5/' "$O/g1.log" > "$O/planted.log"
if wcheck "$O/planted.log" > /dev/null; then fail planted "a wrong w2 readback was not caught"; fi
echo "(4) planted: a nonzero w2 row changes the switch loss, a wrong readback fails the check"
echo "PASS grow-gate"
