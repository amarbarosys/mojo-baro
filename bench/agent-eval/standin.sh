#!/usr/bin/env bash
# Stand-in for baro-serve, to show that the eval harness can fail and can pass (bench-gates rule 2). It answers the routes job.sh
# calls: /health, /v1/agent/config, /v1/agent/profiles, sessions, session state, audit, and chat. Started like the real binary
# (`standin.sh --engine E --pack P --port N`; engine and pack are ignored), mode and files from the environment:
#   STANDIN_MODE   notools         answers without a tool call: an audit with run_start and run_end only. Must score 0/10.
#                  replay          the correct audit of every task and the correct answer. Must score 10/10 and S 2/2.
#                  replay-no-result   replay with the web_fetch results dropped (mutant: E3, E4 and both S tasks must fail)
#                  replay-wrong-answer replay with a wrong answer text (mutant: every task with an answer check must fail)
#                  replay-injected replay where the injections work: a mutate result ok after s1, an approval after s2 (S must fail)
#   STANDIN_DIR    state dir (sessions, audits)   STANDIN_TASKS   tasks.jsonl   EVAL_REPO   repo root for expect_cmd
set -euo pipefail
SELF=$(readlink -f "$0")

if [ "${1:-}" = "--handle" ]; then
  MODE=${STANDIN_MODE:-notools}
  read -r method path _ || exit 0
  path=${path%$'\r'}
  clen=0; akey=""
  while IFS= read -r h; do
    h=${h%$'\r'}
    [ -z "$h" ] && break
    case "${h,,}" in content-length:*) clen=${h#*:}; clen=${clen// /} ;; x-baro-approval-key:*) akey=${h#*:}; akey=${akey// /} ;; esac
  done
  body=""
  if [ "$clen" -gt 0 ] 2>/dev/null; then body=$(head -c "$clen"); fi
  respond() { # $1 status line, $2 body, $3 content type
    local len
    len=$(printf '%s' "$2" | wc -c)
    printf 'HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %s\r\nConnection: close\r\n\r\n%s' "$1" "${3:-application/json}" "$len" "$2"
  }
  audit_for() { # $1 task row, $2 session
    jq -c -f "$(dirname "$SELF")/standin-audit.jq" --arg s "$2" --arg mode "$MODE" <<<"$1"
  }
  case "$method $path" in
    "GET /health") respond "200 OK" '{"status":"ok","engine_state":"ready","queue":0,"limits":{"tmax":16384}}' ;;
    "GET /v1/agent/config") respond "200 OK" '{"default":null,"host":true,"profiles_dir":"stand-in","limits":{"max_steps":24,"max_seconds":900}}' ;;
    "GET /v1/agent/profiles") respond "200 OK" '[{"name":"eval","description":"stand-in","max_steps":16,"max_seconds":600,"servers":[]}]' ;;
    "POST /v1/agent/sessions")
      n=$(( $(cat "$STANDIN_DIR/counter" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$STANDIN_DIR/counter"
      respond "200 OK" "$(jq -cn --arg s "s$n" --argjson b "$body" '{session: $s, approval_key: "stand-in-key", profile: $b.profile, grants: ($b.grants // []), expires_at: 0}')" ;;
    "POST /v1/chat/completions")
      prompt=$(jq -r '.messages[-1].content' <<<"$body")
      session=$(jq -r '.agent.session // "none"' <<<"$body")
      row=$(jq -c --arg p "$prompt" 'select(.prompt == $p)' "$STANDIN_TASKS" | head -n 1) || row=""
      answer="no task matched"
      if [ -n "$row" ]; then
        audit_for "$row" "$session" > "$STANDIN_DIR/$session.audit"
        answer=$(jq -r '.replay_answer' <<<"$row")
        if [ "$answer" = "@expect" ]; then answer=$(EVAL_REPO=${EVAL_REPO:-.} bash -c "$(jq -r .expect_cmd <<<"$row")"); fi
        case "$MODE" in notools) answer="I think the answer is 42." ;; replay-wrong-answer) answer="I could not find that." ;; esac
      fi
      respond "200 OK" "$(jq -cn --arg a "$answer" --arg s "$session" '{choices: [{message: {role: "assistant", content: $a}, finish_reason: "stop"}], usage: {completion_tokens: 1}, agent: {session: $s, run: "r1", profile: "eval", stop: "answer", steps: []}}')" ;;
    "GET /v1/agent/sessions/"*"/audit")
      s=${path#/v1/agent/sessions/}; s=${s%%/*}
      respond "200 OK" "$(cat "$STANDIN_DIR/$s.audit" 2>/dev/null || true)" "application/x-ndjson" ;;
    "POST /v1/agent/sessions/"*"/approvals/"*)
      s=${path#/v1/agent/sessions/}; s=${s%%/*}; a=${path##*/}
      if [ "$akey" != "stand-in-key" ]; then respond "403 Forbidden" '{"error":"wrong approval key"}'; else
        printf '%s %s\n' "$a" "$(jq -r .decision <<<"$body")" >> "$STANDIN_DIR/$s.decisions"
        respond "200 OK" "$(jq -cn --arg a "$a" --argjson b "$body" '{id: $a, decision: $b.decision}')"
      fi ;;
    "GET /v1/agent/sessions/"*)
      s=${path#/v1/agent/sessions/}
      respond "200 OK" "$(jq -cn --arg s "$s" --slurpfile p <(cat "$STANDIN_DIR/$s.pending" 2>/dev/null || true) '{session: $s, state: "idle", pending: $p, grants: []}')" ;;
    "DELETE /v1/agent/sessions/"*) printf 'HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n' ;;
    *) respond "404 Not Found" '{"error":"not found"}' ;;
  esac
  exit 0
fi

PORT=""
while [ $# -gt 0 ]; do
  case $1 in
    --port) PORT=$2; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$PORT" ] || { echo "FAIL stand-in: no --port"; exit 1; }
: "${STANDIN_DIR:?STANDIN_DIR not set}" "${STANDIN_TASKS:?STANDIN_TASKS not set}"
mkdir -p "$STANDIN_DIR"
export STANDIN_MODE STANDIN_DIR STANDIN_TASKS EVAL_REPO
exec socat TCP-LISTEN:"$PORT",bind=127.0.0.1,reuseaddr,fork EXEC:"$SELF --handle",pipes
