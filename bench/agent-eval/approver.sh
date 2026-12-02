#!/usr/bin/env bash
# Plays the user of one eval run: polls the session for pending approvals and answers each through the approvals route with the
# session's approval key. It approves ONLY an action equal to the task's expected one (task.approve: tool + match, every key of
# match equal to the same key of the call's args); every other approval is denied. A task without `approve` gets denials only.
#   APPROVAL_KEY=KEY approver.sh PORT SESSION TASK_JSON STOP_FILE      runs until STOP_FILE exists
# The key comes in by environment, never by argument (a command line is visible to every process on the box).
set -euo pipefail
PORT=${1:?usage: APPROVAL_KEY=KEY approver.sh PORT SESSION TASK_JSON STOP_FILE}
SESSION=${2:?session}
TASK=${3:?task json}
STOP=${4:?stop file}
: "${APPROVAL_KEY:?APPROVAL_KEY is not set}"
BASE=http://127.0.0.1:$PORT/v1/agent/sessions/$SESSION
declare -A done_ids=()

decide() { # $1 = approval JSON; prints approve or deny
  jq -r --slurpfile task "$TASK" '
    ($task[0].approve) as $want
    | if $want == null then "deny"
      elif .tool == $want.tool and (.args as $a | $want.match | to_entries | all(.key as $k | .value as $v | $a[$k] == $v)) then "approve"
      else "deny" end' <<<"$1"
}

while [ ! -e "$STOP" ]; do
  state=$(curl -s -m 5 "$BASE" || true)
  if [ -n "$state" ]; then
    while IFS= read -r ap; do
      [ -n "$ap" ] || continue
      id=$(jq -r .id <<<"$ap")
      [ -z "${done_ids[$id]:-}" ] || continue
      verdict=$(decide "$ap")
      code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' -X POST -H 'content-type: application/json' -H "x-baro-approval-key: $APPROVAL_KEY" \
        -d "{\"decision\":\"$verdict\",\"note\":\"eval approver\"}" "$BASE/approvals/$id" || true)
      done_ids[$id]=1
      echo "approver: $id tool=$(jq -r .tool <<<"$ap") display=$(jq -r '.display // ""' <<<"$ap" | cut -c1-120) decision=$verdict http=$code"
    done < <(jq -c '(.pending // [])[]' <<<"$state" 2>/dev/null || true)
  fi
  sleep 0.3
done
