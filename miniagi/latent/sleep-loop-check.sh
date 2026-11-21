#!/usr/bin/env bash
# sleep-loop-check: CPU gate for sleep-select.sh and sleep-cut.sh on synthetic sessions, with planted defects.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$(dirname "$0")"
T=$(cd ../.. && pwd)/.work/sleep-loop-check; rm -rf "$T"; mkdir -p "$T/st"
S=$T/s.jsonl
t() { printf '{"ts":1,"serial":"x","model_sha":"m","user":"%s","calls":%s,"reply":"r","verdict":{"ok":%s,"family":"%s"},"correction":%s}\n' "$@"; }
{
  t "q1" '[{"name":"calc","args":{"e":"1+1"},"result":"2"}]' true calc null
  t "q2" '[{"name":"calc","args":{"e":"2*3"},"error":"bad expr"}]' true calc null
  t "q3" '[{"name":"now","args":{},"result":"t"}]' false now null
  t "q4" '[{"name":"now","args":{},"result":"t"}]' true now '"wrong time"'
  t "q5" '[{"name":"note_save","args":{"t":"a"}},{"name":"note_save","args":{"t":"a"}}]' true note_save null
  t "q6" '[{"name":"web_search","args":{"q":"x"},"result":"y"}]' true web_search null
  t "q3" '[{"name":"now","args":{},"result":"t"}]' false now null
} > "$S"
o=$(./sleep-select.sh "$T/o" "$S") || fail select "$o"
[ "$(wc -l < "$T/o/fragile.jsonl")" = 4 ] || fail select "fragile $(wc -l < "$T/o/fragile.jsonl") != 4 (q2 error, q3 dup once, q4 correction, q5 repeat)"
jq -e 'select(.user == "q1" or .user == "q6")' "$T/o/fragile.jsonl" > /dev/null && fail select "a healthy turn was picked"
top=$(head -1 "$T/o/families.tsv" | cut -f1); [ "$top" = now ] || fail weights "top family $top != now"
sum=$(awk -F'\t' '{s += $5} END {printf "%.2f", s}' "$T/o/families.tsv"); [ "$sum" = 1.00 ] || fail weights "sum $sum"
ws=$(awk -F'\t' '$1 == "web_search" {print $5}' "$T/o/families.tsv"); [ -n "$ws" ] && awk -v w="$ws" 'BEGIN{exit !(w > 0)}' || fail weights "web_search floor missing"
# planted defect 1: a turn without verdict.family must be refused
printf '{"user":"z","calls":[],"verdict":{"ok":true}}\n' > "$T/bad.jsonl"
./sleep-select.sh "$T/b" "$T/bad.jsonl" > /dev/null 2>&1 && fail mutant "schema hole not refused"
# sleep-cut: 03:00 local, phone charging 80 %, 4 fragile, min 3 -> CUT
night=$(date -d 'today 03:00' +%s); day=$(date -d 'today 14:00' +%s)
ok='echo AC powered: true; echo level: 80'
r=$(NOW=$night MIN_FRAGILE=3 IGNORE_GPU=1 CHARGE_CMD="bash -c '$ok'" ./sleep-cut.sh "$T/st" "$T/o" p1) || fail cut "$r"
[[ $r == CUT* ]] || fail cut "$r"
# planted defect 2: daytime -> WAIT 3
set +e; r=$(NOW=$day MIN_FRAGILE=3 IGNORE_GPU=1 CHARGE_CMD="bash -c '$ok'" ./sleep-cut.sh "$T/st" "$T/o" p1); rc=$?; set -e
[ $rc = 3 ] || fail mutant "daytime cut rc $rc: $r"
# planted defect 3: phone on battery -> WAIT 3
set +e; r=$(NOW=$night MIN_FRAGILE=3 IGNORE_GPU=1 CHARGE_CMD="bash -c 'echo AC powered: false; echo level: 90'" ./sleep-cut.sh "$T/st" "$T/o" p1); rc=$?; set -e
[ $rc = 3 ] || fail mutant "unplugged cut rc $rc: $r"
# planted defect 4: too few fragile, last sleep yesterday -> WAIT 3
echo $(( night - 86400 )) > "$T/st/last-sleep"
set +e; r=$(NOW=$night MIN_FRAGILE=40 IGNORE_GPU=1 ./sleep-cut.sh "$T/st" "$T/o"); rc=$?; set -e
[ $rc = 3 ] || fail mutant "few-fragile cut rc $rc: $r"
rm -rf "$T"
echo "PASS sleep-loop-check: select 4/7 fragile, weights sum 1, 4 planted defects caught"
