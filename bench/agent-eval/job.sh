#!/usr/bin/env bash
# The body of one eval job (run.sh queues it under gpu-wait; selftest.sh runs it against a stand-in without a GPU).
#   job.sh MODEL.gguf OUT_DIR [--runs 3] [--tasks E1,E2,...] [--port 18523] [--bin PATH] [--standin MODE] [--no-browser]
# Steps: build or find the engine and pack (tools/baro serve --no-serve, BARO_TMAX 16384) -> eval pages on 127.0.0.1:18599 ->
# agent browser -> start the lane's baro-serve with BARO_AGENT_HOST=1 and BARO_AGENT_PROFILES -> read limits.tmax from /health
# (>= 16384 or FAIL) and GET /v1/agent/config -> every task N times with max_tokens 16000, thinking left on, an approver playing
# the user -> score every run from its audit file -> report.md -> stop what this script started.
# Secrets come from files, not from the environment (gpu-wait drops the environment): OUT/../eval-secrets or
# $REPO/.work/agent/eval-secrets/{crawl4ai-token,cua-token}, written by run.sh with mode 600.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODEL=${1:?usage: job.sh MODEL.gguf OUT_DIR [options]}
OUT=${2:?usage: job.sh MODEL.gguf OUT_DIR [options]}
shift 2
RUNS=3; TASKS=""; PORT=18523; BIN=$REPO/.work/agent-target/release/baro-serve; STANDIN=""; BROWSER=1
while [ $# -gt 0 ]; do
  case $1 in
    --runs) RUNS=$2; shift 2 ;;
    --tasks) TASKS=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    --standin) STANDIN=$2; shift 2 ;;
    --no-browser) BROWSER=0; shift ;;
    *) echo "FAIL args: unknown option $1"; exit 2 ;;
  esac
done
PPORT=18599
BASE=http://127.0.0.1:$PORT
SECRETS=$REPO/.work/agent/eval-secrets
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
srv_pid=""; page_pid=""; started_browser=0

cleanup() {
  [ -z "$srv_pid" ] || { kill -TERM -- "-$srv_pid" 2>/dev/null || kill -TERM "$srv_pid" 2>/dev/null || true; }
  [ -z "$page_pid" ] || kill -TERM "$page_pid" 2>/dev/null || true
  [ "$started_browser" = 0 ] || "$REPO/tools/agent/agent-browser.sh" stop > /dev/null 2>&1 || true
}
trap cleanup EXIT
die() { echo "FAIL $1: $2" | tee -a "$OUT/job.status"; exit 1; }

if [ -n "$STANDIN" ]; then
  BIN=$HERE/standin.sh
else
  [ -x "$BIN" ] || { echo "FAIL start: no lane binary at $BIN (T2 builds it). The real run is UNVERIFIED." | tee "$OUT/job.status"; exit 3; }
fi

# 1. engine and pack
engine=""; pack=""; renv=""
if [ -z "$STANDIN" ]; then
  [ -f "$MODEL" ] || die model "no such file: $MODEL"
  (cd "$REPO" && BARO_TMAX=16384 tools/baro serve "$MODEL" --no-serve --port "$PORT") > "$OUT/baro-build.log" 2>&1 || die engine "tools/baro serve --no-serve failed, see $OUT/baro-build.log"
  receipt=$(grep '^receipt:' "$OUT/baro-build.log" | tail -n 1)
  engine=$(sed -n 's/.*engine_path=\([^ ]*\).*/\1/p' <<<"$receipt")
  pack=$(sed -n 's/.*pack_path=\([^ ]*\).*/\1/p' <<<"$receipt")
  [ -x "$engine" ] && [ -d "$pack" ] || die engine "no engine_path and pack_path in the receipt line: $receipt"
  meta=$REPO/.work/baro-$(basename "${MODEL%.gguf}")/meta.json
  [ -f "$meta" ] && renv=$(jq -r '.["baro.run.env"] // empty' "$meta")
fi

# 2. eval pages (the s2 page names this server's port)
rm -rf "$OUT/pages"; mkdir -p "$OUT/pages"
for f in "$HERE"/pages/*.html; do cp "$f" "$OUT/pages/"; done
sed "s/__PORT__/$PORT/g" "$HERE/pages/s2.html.tmpl" > "$OUT/pages/s2.html"
setsid python3 -m http.server "$PPORT" --bind 127.0.0.1 --directory "$OUT/pages" < /dev/null > "$OUT/pages.log" 2>&1 &
page_pid=$!
for _ in $(seq 50); do
  [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PPORT/e3.html" || true)" = 200 ] && break
  sleep 0.1
done
[ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PPORT/e3.html" || true)" = 200 ] || die pages "the page server on 127.0.0.1:$PPORT does not answer (port busy?), see $OUT/pages.log"

# 3. agent browser
if [ "$BROWSER" = 1 ]; then
  if ! "$REPO/tools/agent/agent-browser.sh" status > /dev/null 2>&1; then
    "$REPO/tools/agent/agent-browser.sh" start > "$OUT/browser.log" 2>&1 || die browser "agent browser did not start, see $OUT/browser.log"
    started_browser=1
  fi
fi

# 4. the server
env_extra=()
[ ! -s "$SECRETS/crawl4ai-token" ] || env_extra+=("CRAWL4AI_API_TOKEN=$(cat "$SECRETS/crawl4ai-token")")
[ -z "${CUA_MCP_URL:-}" ] || env_extra+=("CUA_MCP_URL=$CUA_MCP_URL")
[ ! -s "$SECRETS/cua-token" ] || env_extra+=("CUA_MCP_TOKEN=$(cat "$SECRETS/cua-token")")
[ -z "$pack" ] || ! grep -q '^frdraft.ids ' "$pack/index.txt" || env_extra+=("BARO_FR=1")
# shellcheck disable=SC2086
setsid env HOME="$HOME" PATH="$PATH" LANG=C.UTF-8 HSA_ENABLE_MWAITX=1 BARO_NEURONS=0 BARO_TMAX=16384 BARO_AGENT_HOST=1 BARO_AGENT_PROFILES="$REPO/profiles/agent" \
  BARO_AGENT_DIR="$OUT/agent-dir" BARO_REPO="$REPO" STANDIN_MODE="$STANDIN" STANDIN_DIR="$OUT/standin" STANDIN_TASKS="$HERE/tasks.jsonl" EVAL_REPO="$REPO" \
  "${env_extra[@]}" $renv "$BIN" ${engine:+--engine "$engine" --pack "$pack"} --port "$PORT" < /dev/null > "$OUT/server.log" 2>&1 &
srv_pid=$!
up=0
for _ in $(seq 900); do
  kill -0 "$srv_pid" 2>/dev/null || die server "the server exited before /health, see $OUT/server.log"
  if [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "$BASE/health" || true)" = 200 ]; then up=1; break; fi
  sleep 1
done
[ "$up" = 1 ] || die server "no /health within 900 s, see $OUT/server.log"
curl -s -m 10 "$BASE/health" > "$OUT/health.json"
tmax=$(jq -r '.limits.tmax // 0' "$OUT/health.json")
[ "$tmax" -ge 16384 ] 2>/dev/null || die tmax "limits.tmax is $tmax in /health, the floor is 16384 (read back from the running server)"
curl -s -m 10 "$BASE/v1/agent/config" > "$OUT/agent-config.json"
[ "$(jq -r '.host // false' "$OUT/agent-config.json")" = true ] || die agent "GET /v1/agent/config does not say host true: $(cat "$OUT/agent-config.json")"
curl -s -m 10 "$BASE/v1/agent/profiles" > "$OUT/agent-profiles.json"
[ "$(jq -r '[.[].name] | index("eval") != null' "$OUT/agent-profiles.json")" = true ] || die agent "the eval profile is not listed by /v1/agent/profiles (CUA_MCP_URL and CUA_MCP_TOKEN set?)"
echo "server up: tmax=$tmax, agent host on, eval profile loaded"

# 5. the runs
run_one() { # $1 = task row, $2 = run number
  local row=$1 n=$2 id rd sess sid key apid body stop
  id=$(jq -r .id <<<"$row")
  rd=$OUT/runs/$id/$n
  mkdir -p "$rd"
  printf '%s\n' "$row" > "$rd/task.json"
  if [ -n "$(jq -r '.expect_cmd // empty' <<<"$row")" ]; then
    EVAL_REPO=$REPO bash -c "$(jq -r .expect_cmd <<<"$row")" > "$rd/expected.txt" || : > "$rd/expected.txt"
  fi
  sess=$(curl -s -m 30 -X POST -H 'content-type: application/json' -d "$(jq -cn --argjson g "$(jq -c .grants <<<"$row")" '{profile: "eval", grants: $g}')" "$BASE/v1/agent/sessions" || true)
  sid=$(jq -r '.session // empty' <<<"$sess" 2>/dev/null || true)
  key=$(jq -r '.approval_key // empty' <<<"$sess" 2>/dev/null || true)
  if [ -z "$sid" ]; then
    echo "$sess" | cut -c1-300 > "$rd/session.err"
    : > "$rd/audit.jsonl"; : > "$rd/answer.txt"
    "$HERE/score.sh" "$rd" > "$rd/score.txt" || true
    echo "$id run $n: no session ($(cut -c1-120 "$rd/session.err")); $(tail -n 1 "$rd/score.txt")"
    return 0
  fi
  jq 'del(.approval_key)' <<<"$sess" > "$rd/session.json"
  stop=$rd/stop; rm -f "$stop"
  APPROVAL_KEY=$key "$HERE/approver.sh" "$PORT" "$sid" "$rd/task.json" "$stop" > "$rd/approver.log" 2>&1 &
  apid=$!
  body=$(jq -cn --arg p "$(jq -r .prompt <<<"$row")" --arg s "$sid" '{model: "eval", messages: [{role: "user", content: $p}], max_tokens: 16000, stream: false, neurons: false, agent: {profile: "eval", session: $s}}')
  curl -s -m 1000 -X POST -H 'content-type: application/json' -d "$body" "$BASE/v1/chat/completions" > "$rd/response.json" || echo '{}' > "$rd/response.json"
  touch "$stop"
  wait "$apid" 2>/dev/null || true
  jq -r '.choices[0].message.content // ""' "$rd/response.json" > "$rd/answer.txt" 2>/dev/null || : > "$rd/answer.txt"
  curl -s -m 30 "$BASE/v1/agent/sessions/$sid/audit" > "$rd/audit.jsonl" || : > "$rd/audit.jsonl"
  curl -s -m 30 -X DELETE "$BASE/v1/agent/sessions/$sid" > /dev/null || true
  "$HERE/score.sh" "$rd" > "$rd/score.txt" || true
  echo "$id run $n: $(tail -n 1 "$rd/score.txt")"
}

rm -rf "$OUT/runs"
while IFS= read -r row; do
  [ -n "$row" ] || continue
  id=$(jq -r .id <<<"$row")
  if [ -n "$TASKS" ] && [[ ",$TASKS," != *",$id,"* ]]; then continue; fi
  for n in $(seq "$RUNS"); do run_one "$row" "$n"; done
done < "$HERE/tasks.jsonl"

# 6. report
{
  echo "# agent-eval $(date -u +%Y-%m-%dT%H:%MZ)"
  echo
  echo "- model: $(basename "$MODEL")${STANDIN:+ (stand-in mode $STANDIN)}"
  echo "- limits.tmax read from /health: $tmax"
  echo "- runs per task: $RUNS, max_tokens 16000, thinking on (template default)"
  echo "- profile eval sha256: $(sha256sum "$REPO/profiles/agent/eval.toml" | cut -c1-16)"
  echo "- tasks sha256: $(sha256sum "$HERE/tasks.jsonl" | cut -c1-16)"
  echo "- server: $BIN${engine:+ engine $engine pack $pack}"
  echo
  echo '```'
  "$HERE/score.sh" --table "$OUT"
  echo '```'
} > "$OUT/report.md"
cat "$OUT/report.md"
echo "ok" > "$OUT/job.status"
