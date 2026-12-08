#!/usr/bin/env bash
# sleep-cut: the scissors of the sleep loop. Decides whether tonight's sleep starts. Prints one line and exits
#   0 CUT <reason>   start sleep now
#   3 WAIT <reason>  not yet
#   1 FAIL <step>: <why>
# Usage: sleep-cut.sh STATE_DIR FRAGILE_DIR [SERIAL...]
#   STATE_DIR/last-sleep holds the epoch of the last finished sleep (absent = never).
#   FRAGILE_DIR is sleep-select's output for the sessions since then.
# Env: MIN_FRAGILE (40) fragile turns needed; MAX_DAYS (3) cut anyway after this many days if MIN_FRAGILE/4 reached;
#   HOURS (1-6) local hours sleep may start; NOW (epoch, tests); CHARGE_CMD (tests: replaces the adb battery read).
# Every listed phone must be powered and >= 50 % so the morning push and gate can run; the GPU must have no running
# gpu-wait job unless IGNORE_GPU=1.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
wait_() { echo "WAIT $1"; exit 3; }
st=${1:?usage: sleep-cut.sh STATE_DIR FRAGILE_DIR [SERIAL...]}; fd=${2:?FRAGILE_DIR}; shift 2
now=${NOW:-$(date +%s)}; hours=${HOURS:-1-6}; minf=${MIN_FRAGILE:-40}; maxd=${MAX_DAYS:-3}
[ -f "$fd/fragile.jsonl" ] || fail input "no $fd/fragile.jsonl (run sleep-select first)"
h=$(date -d "@$now" +%-H); lo=${hours%-*}; hi=${hours#*-}
{ [ "$h" -ge "$lo" ] && [ "$h" -le "$hi" ]; } || wait_ "hour $h outside $hours"
for s in "$@"; do
    b=$(if [ -n "${CHARGE_CMD:-}" ]; then eval "$CHARGE_CMD"; else adb -s "$s" shell dumpsys battery; fi 2>/dev/null | tr -d '\r') \
        || wait_ "$s not reachable"
    lvl=$(awk -F': ' '/^ *level:/{print $2; exit}' <<<"$b")
    ac=$(grep -cE '^ *(AC|USB|Wireless) powered: true' <<<"$b" || true)
    [ -n "$lvl" ] || wait_ "$s battery unreadable"
    { [ "$ac" -gt 0 ] && [ "$lvl" -ge 50 ]; } || wait_ "$s not charging or below 50% (level $lvl)"
done
if [ "${IGNORE_GPU:-0}" != 1 ]; then
    busy=$(gpu-wait list 2>/dev/null | grep -ci 'running' || true)
    [ "$busy" -eq 0 ] || wait_ "GPU busy ($busy running)"
fi
n=$(wc -l < "$fd/fragile.jsonl")
last=$(cat "$st/last-sleep" 2>/dev/null || echo 0); days=$(( (now - last) / 86400 ))
if [ "$n" -ge "$minf" ]; then echo "CUT $n fragile turns >= $minf"; exit 0; fi
if [ "$days" -ge "$maxd" ] && [ "$n" -ge $(( minf / 4 )) ]; then echo "CUT $days days since last sleep, $n fragile"; exit 0; fi
wait_ "$n fragile < $minf, $days days since last sleep"
