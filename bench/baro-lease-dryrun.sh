#!/usr/bin/env bash
# CPU dry run of bench/baro-lease.sh on bench/stub-engine.py (gpu-lane-budget rule 7):
# one lease, two A/B runs against it (table both times), one run with a different MEGA that
# must FAIL `lease mismatch`, then stop. One stub server must exist the whole time.
#   bench/baro-lease-dryrun.sh OUT
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
d=$(realpath -m "${1:?usage: baro-lease-dryrun.sh OUT}"); rm -rf "$d"; mkdir -p "$d"
export ENGINE=$here/bench/stub-engine.py FAKE_OUT=$d/requests.jsonl RESIDENT_NEED_MB=0 FIT_MARGIN_MB=0 \
  MEGA=1 MEM_PCT=2 WARM=1 ARMS=persona ONLY="t01_linear_move t02_constant_rotation" \
  PERSONA=$here/.work/regescore-ab/persona-pin/persona-video.jinja PERSONA_SHA=91e834ef4d0d5a09 \
  LOAD_START_MAX=${LOAD_START_MAX:-1000} LOAD_RUN_MAX=${LOAD_RUN_MAX:-1000}   # a stub times nothing; the load gate still samples
fail() { echo "FAIL $1"; exit 1; }
DRY=1 "$here/bench/baro-lease.sh" start "$d/lease" || fail "lease start"
( while :; do echo "$(pgrep -fc '^python3 .*stub-engine') $(pgrep -fc '^[^ ]*/baro-serve --engine [^ ]*stub-engine')"; sleep 0.5; done ) > "$d/pgrep.txt" &
watch=$!; trap 'kill $watch 2>/dev/null; "$here/bench/baro-lease.sh" stop "$d/lease" > /dev/null 2>&1' EXIT
"$here/bench/baro-lease.sh" status "$d/lease" > "$d/status.txt" || fail "lease status"
for r in run1 run2; do
  LEASE=$d/lease/lease.json "$here/bench/regescore-blender-ab.sh" baro "$d/$r/baro" > "$d/$r.log" 2>&1 || fail "$r: $(tail -1 "$d/$r.log")"
  "$here/bench/regescore-blender-ab-table.sh" "$d/$r" > "$d/$r/TABLE.tsv"
  (( $(grep -c $'^baro\tpersona\tt0' "$d/$r/TABLE.tsv") == 2 )) || fail "$r: table has no 2 task rows, see $d/$r/TABLE.tsv"
  grep -q '^lease ' "$d/$r/baro/arm.txt" || fail "$r: arm.txt does not name the lease"
done
rc=0; MEGA=0 LEASE=$d/lease/lease.json "$here/bench/regescore-blender-ab.sh" baro "$d/mismatch/baro" > "$d/mismatch.log" 2>&1 || rc=$?
((rc == 1)) && grep -q '^FAIL lease mismatch: env' "$d/mismatch.log" || fail "mismatch run exit $rc: $(tail -1 "$d/mismatch.log")"
kill $watch; trap - EXIT
"$here/bench/baro-lease.sh" stop "$d/lease" > "$d/stop.txt" || fail "lease stop: $(cat "$d/stop.txt")"
grep -q 'PASS baro lease served' "$d/stop.txt" && [[ $(tail -1 "$d/lease/job.log") == "lease job exit 0" ]] \
  || fail "lease job did not end clean: $(tail -1 "$d/lease/job.log")"
counts=$(sort -u "$d/pgrep.txt" | tr '\n' ',')
[[ $counts == "1 1," ]] || fail "stub server count over the runs: $counts (want only '1 1')"
! pgrep -f '^python3 .*stub-engine|^[^ ]*/baro-serve --engine [^ ]*stub-engine' > /dev/null || fail "a stub server outlived stop"
(( $(grep -c 'engine pool ready' "$d/lease/server.log") == 1 )) || fail "server.log shows more than one load"
echo "PASS lease dry run: 2 runs on one server ($(wc -l < "$d/pgrep.txt") samples of '1 1'), mismatch refused, stopped clean -> $d"
