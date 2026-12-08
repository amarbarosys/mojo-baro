#!/usr/bin/env bash
# ecool-gate.sh OUT: error-annealed cooldown gate (ecool=F), ONE gpu-wait job of three 20-update runs, nothing else.
#   BASE = the same build from commit 22397bd (before ecool), BIN = the build with ecool. Checks:
#   (1) ecool=0 leaves the updates untouched: params.f32 after 20 updates (cool=0.2) is byte-identical to BASE;
#   (2) ecool=0.25 cool=0.5: the line "ECOOL it N replay K" appears for N = 10..19 only (the cooldown), K = round(0.25 * 32) = 8;
#   (3) the replay offsets of update N equal the top-8 offsets selected after update N - 1 (both printed), and a planted
#       fault (one replayed offset changed in the log) must make that comparison FAIL.
#   BIN=.work/latent63m/inv512 BASE=.work/latent63m/inv512-base TOK=.work/tokq miniagi/latent/ecool-gate.sh .work/ecoolgate
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); BIN=${BIN:?}; BASE=${BASE:?}; TOK=${TOK:?}
[ -x "$R/$BIN" ] || [ -x "$BIN" ] || fail bin "$BIN missing"
[ -x "$R/$BASE" ] || [ -x "$BASE" ] || fail bin "$BASE missing"
mkdir -p "$O/base" "$O/off" "$O/on"
T="corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=512 lr=3e-4 warmup=30 zinit=1"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash -c "
  $BASE toks 20 32 1 $O/base 32 $T cool=0.2 > $O/base.log 2>&1 &&
  $BIN toks 20 32 1 $O/off 32 $T cool=0.2 ecool=0 > $O/off.log 2>&1 &&
  $BIN toks 20 32 1 $O/on 32 $T cool=0.5 ecool=0.25 > $O/on.log 2>&1") || fail run "see $O/*.log"
cmp -s "$O/base/params.f32" "$O/off/params.f32" || fail identical "ecool=0 params differ from the build without ecool"
echo "(1) ecool=0 params byte-identical to BASE"
! grep -q '^ECOOL' "$O/off.log" || fail off "ECOOL lines with ecool=0"
got=$(grep -E '^ECOOL it [0-9]+ replay' "$O/on.log" | awk '{print $3 ":" $5}' | tr '\n' ' ')
want=$(for i in $(seq 10 19); do printf '%s:8 ' "$i"; done)
[ "$got" = "$want" ] || fail replay "got [$got] want [$want]"
echo "(2) replay lines for it 10..19 only, K = 8"
check() {  # $1 log: for N = 10..19 print the previous top-8 and the replayed offsets, exit 1 on any difference
  awk '/^ECOOL top it/ {top[$4 + 1] = $6} /^ECOOL use it/ {use[$4] = $6}
       END {bad = 0; for (i = 10; i <= 19; i++) {print "it", i, "top", top[i], "use", use[i]; if (top[i] == "" || top[i] != use[i]) bad++}; exit bad ? 1 : 0}' "$1"
}
check "$O/on.log" || fail offsets "replayed offsets differ from the previous update's top-8"
sed -E '/^ECOOL use it 15 /s/offs ([0-9]+)/offs 9\1/' "$O/on.log" > "$O/planted.log"
if check "$O/planted.log" > /dev/null; then fail planted "a changed replay offset was not caught"; fi
echo "(3) replayed offsets equal the previous top-8; planted fault caught"
echo "PASS ecool-gate"
