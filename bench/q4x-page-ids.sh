#!/usr/bin/env bash
# Identity across the arms of bench/q4x-page-ab.sh. usage: bench/q4x-page-ids.sh OUT NG REF_LABEL LABEL...
# REF_LABEL pass 1 is the reference (the arm with the full prompt list). Every listed LABEL and REF_LABEL must have
# its pass files (p1, p2); every line of them must carry a tag the reference knows, NG ids, and the reference's ids.
# Fails closed: a missing file, an unknown tag, a short line or zero candidate comparisons is FAIL (exit 1).
set -euo pipefail
OUT=${1:?usage: q4x-page-ids.sh OUT NG REF_LABEL LABEL...}; NG=${2:?ng}; REF=${3:?reference label}; shift 3
fail() { echo "FAIL identity: $1"; exit 1; }
[ -s "$OUT/$REF.ids.p1" ] || fail "no $OUT/$REF.ids.p1"
[ "$#" -ge 1 ] || fail "no candidate arm named"
n=0; bad=0
for L in "$REF" "$@"; do for ps in 1 2; do
  f="$OUT/$L.ids.p$ps"; [ -s "$f" ] || fail "missing $f"
  [ "$L" = "$REF" ] && [ "$ps" = 1 ] && continue
  while read -r _ tag _ rest; do
    [ "$(echo "$rest" | wc -w)" = "$NG" ] || fail "$tag in $(basename "$f") has $(echo "$rest" | wc -w) ids, expected $NG"
    want=$(awk -v t="$tag" '$2 == t {$1 = ""; $2 = ""; $3 = ""; sub(/^ +/, ""); print}' "$OUT/$REF.ids.p1")
    [ -n "$want" ] || fail "$tag in $(basename "$f") is not a tag of $REF"
    n=$((n + 1)); [ "$want" = "$rest" ] || { bad=$((bad + 1)); echo "differs: $tag in $(basename "$f") against $REF.ids.p1"; }
  done < "$f"
done; done
[ "$n" -gt 0 ] || fail "nothing compared"
[ "$bad" = 0 ] || fail "$bad of $n prompt comparisons differ"
echo "identity PASS: $n prompt comparisons x $NG ids against $REF pass 1, arms: $REF $*"
