#!/usr/bin/env bash
# metis-toolgate: held-out tool use of a Metis GGUF through the real harness (metis-chat.sh --batch, real tools).
# Questions: the first phrasing of each held-out toolgen subject (js, brain, web; never in train). Per question:
#   called = the expected tool was called; valid = that call ran without "error"; used = the final answer shares a word
#   (>= 4 chars, or a number) with that call's real result. Score = used. Bars are frozen in the prereg before a run.
#   metis-toolgate.sh MODEL.gguf HELDOUT_DIR OUT_DIR [NJS NBRAIN NWEB NCALC]    (defaults 30 20 10 20, 0 skips a kind; env TEMPLATE, COMPACT as metis-chat)
# Standard: the trained F32 weights on the GPU (Q8=0, NGL=99, PORT 8795), so run it inside `gpu-wait run --shared --vram 2`.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
export Q8=${Q8:-0} NGL=${NGL:-99} PORT=${PORT:-8795}
H=$(cd "$(dirname "$0")" && pwd)
M=${1:?MODEL.gguf}; D=${2:?HELDOUT_DIR}; O=${3:?OUT_DIR}; mkdir -p "$O"
: > "$O/q.txt"; : > "$O/want.txt"
for k in js:${4:-30}:run_js brain:${5:-20}:brain_ask web:${6:-10}:web_fetch calc:${7:-20}:calc; do
  IFS=: read -r kind n tool <<< "$k"
  [ "$n" -gt 0 ] || continue
  [ -s "$D/$kind.heldout.jsonl" ] || fail data "$D/$kind.heldout.jsonl missing"
  # odd lines (first phrasing), each question once: the old odd-line pick put one js question in 8 of 56 slots (2026-11-22)
  jq -c -s --argjson n "$n" '[.[range(0; length; 2)]] | reduce .[] as $r ([]; if any(.[]; .q == $r.q) then . else . + [$r] end) | .[:$n][]' \
    "$D/$kind.heldout.jsonl" > "$O/$kind.q.jsonl"
  jq -r .q "$O/$kind.q.jsonl" >> "$O/q.txt"
  jq -r --arg t "$tool" --arg k "$kind" '"\($k) \($t)"' "$O/$kind.q.jsonl" >> "$O/want.txt"
done
"$H/metis-chat.sh" "$M" --batch "$O/q.txt" "$O/out.jsonl" || fail harness "metis-chat --batch"
[ "$(wc -l < "$O/out.jsonl")" -eq "$(wc -l < "$O/q.txt")" ] || fail count "$(wc -l < "$O/out.jsonl") answers for $(wc -l < "$O/q.txt") questions"
paste -d' ' "$O/want.txt" <(jq -c . "$O/out.jsonl") | while read -r kind tool row; do
  jq -c --arg k "$kind" --arg t "$tool" '([.calls[] | select(.name == $t)][0]) as $c
    | ([.answer | ascii_downcase | scan("[a-z0-9_./-]{4,}|[0-9]+")] | unique) as $w
    | {kind: $k, called: ($c != null), valid: ($c != null and ($c.result | startswith("error") | not)),
       used: ($c != null and ($c.result | startswith("error") | not) and ([$w[] as $x | ($c.result | ascii_downcase | contains($x))] | any)),
       ncalls: (.calls | length), maxmsg: ([.calls | group_by(.msg)[] | length] | max // 0)}' <<< "$row"
done > "$O/score.jsonl"
jq -rs 'group_by(.kind)[] | "\(.[0].kind) n=\(length) called=\(map(select(.called)) | length) valid=\(map(select(.valid)) | length) used=\(map(select(.used)) | length) calls=\(map(.ncalls) | add) max_per_msg=\(map(.maxmsg) | max)"' "$O/score.jsonl" | tee "$O/summary.txt"
echo "TOTAL used=$(jq -s 'map(select(.used)) | length' "$O/score.jsonl") of $(wc -l < "$O/score.jsonl")" | tee -a "$O/summary.txt"
