#!/usr/bin/env bash
# Stub of `xbridge apply` (docs/design/xfuse.md 6.5) for the coordinator tests: checks the .bhid, the spans file and
# the .xbr header line (layer, hm), writes a valid .bemb of zero rows with (t,x,y) = (j,j,j), n_pos = n_tok, and prints
# the one JSON line. The .xbr only needs its first line: `baro-xbridge v1 ... hm=H hs=S layer=L ...`.
#   stub_xbridge.sh apply BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N]
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
[ "${1:-}" = apply ] || fail usage "only apply is stubbed"
[ $# -ge 5 ] || fail usage "apply BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N]"
xbr=$2; bhid=$3; spans=$4; out=$5; max=4096
[ -n "${6:-}" ] && max=${6#max_rows=}
[ -f "$xbr" ] && [ -f "$bhid" ] && [ -f "$spans" ] || fail files "missing input"
u32() { od -An -tu4 -j"$2" -N4 "$1" | tr -d ' '; }
le32() { printf "$(printf '\\x%02x\\x%02x\\x%02x\\x%02x' $(($1 & 255)) $((($1 >> 8) & 255)) $((($1 >> 16) & 255)) $((($1 >> 24) & 255)))"; }
[ "$(head -c 4 "$bhid")" = BHID ] || fail bhid "bad magic"
rows=$(u32 "$bhid" 8); hm=$(u32 "$bhid" 12); layer=$(u32 "$bhid" 16)
hdr=$(head -n 1 "$xbr")
field() { tr ' ' '\n' <<<"$hdr" | sed -n "s/^$1=//p" | head -1; }
[ "$(field layer)" = "$layer" ] || fail layer ".bhid layer $layer, .xbr layer $(field layer)"
[ "$(field hm)" = "$hm" ] || fail hm ".bhid H $hm, .xbr hm $(field hm)"
hs=$(field hs)
m_count=$(sed -n 's/^m //p' "$spans" | wc -w)
[ "$m_count" = "$rows" ] || fail spans "m has $m_count entries, the .bhid has $rows rows"
n_out=$(sed -n 's/^s //p' "$spans" | wc -w)
[ "$n_out" -gt 0 ] || fail spans "s is empty"
n=$n_out; [ "$n" -gt "$max" ] && n=$max
{
  printf 'BEMB'; le32 1; le32 "$n"; le32 "$hs"; le32 "$n"
  for ((j = 0; j < n; j++)); do le32 "$j"; le32 "$j"; le32 "$j"; done
  head -c $((4 * n * hs)) /dev/zero
} >"$out"
sha=$(sha256sum "$xbr" | cut -d' ' -f1)
echo "{\"rows\":$n,\"n_embd\":$hs,\"ms\":1,\"bridge_sha\":\"$sha\"}"
