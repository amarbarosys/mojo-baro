#!/usr/bin/env bash
# sleep-select: pick the day's fragile turns from baro.apk session logs and weight the dream targets (sleep loop,
# docs/plans/2026-11-21-metis-sleep-loop.md).
#   sleep-select.sh OUT_DIR SESSIONS.jsonl...
# Input, one JSON object per turn (w04 writer contract):
#   {"ts":..,"serial":"..","model_sha":"..","user":"..","calls":[{"name":"..","args":{..},"result":"..","error":".."}],
#    "reply":"..","verdict":{"ok":true|false,"family":"<tool family>"},"correction":"..."|null}
# A turn is fragile when verdict.ok is false, a call has an error, the user corrected it, or one call repeats.
# Writes OUT_DIR/fragile.jsonl (the fragile turns, deduped by user text) and OUT_DIR/families.tsv
# (family TAB turns TAB fragile TAB fail_rate TAB dream_weight; weights sum to 1, floor 0.02 for every seen family).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
out=${1:?usage: sleep-select.sh OUT_DIR SESSIONS.jsonl...}; shift
[ $# -gt 0 ] || fail input "no session files"
for f in "$@"; do [ -s "$f" ] || fail input "empty or missing $f"; done
mkdir -p "$out"
all=$(cat "$@" | jq -c 'select(type == "object")') || fail parse "a session file is not JSON lines"
[ -n "$all" ] || fail input "no turns"
missing=$(jq -s '[.[] | select((.verdict.family // "") == "" or (.user // "") == "")] | length' <<<"$all")
[ "$missing" = 0 ] || fail schema "$missing turns without verdict.family or user"
frag='(.verdict.ok == false) or ([.calls[]? | select((.error // "") != "")] | length > 0)
      or ((.correction // "") != "") or (([.calls[]? | [.name, (.args | tostring)]] | length) > ([.calls[]? | [.name, (.args | tostring)]] | unique | length))'
jq -c "select($frag)" <<<"$all" | jq -sc 'unique_by(.user)[]' > "$out/fragile.jsonl"
jq -sr "
  group_by(.verdict.family) | map({f: .[0].verdict.family, n: length, k: (map(select($frag)) | length)})
  | (map(.k) | add) as \$tot | map(. + {r: (.k / .n), w: (if \$tot > 0 then .k / \$tot else 1 / length end)})
  | map(. + {w: ([.w, 0.02] | max)}) | (map(.w) | add) as \$s
  | sort_by(-.w) | .[] | [.f, .n, .k, (.r * 1000 | round / 1000), (.w / \$s * 1000 | round / 1000)] | @tsv" <<<"$all" > "$out/families.tsv"
n=$(wc -l < "$out/fragile.jsonl"); t=$(jq -s length <<<"$all")
echo "PASS sleep-select: $n fragile of $t turns, $(wc -l < "$out/families.tsv") families -> $out"
