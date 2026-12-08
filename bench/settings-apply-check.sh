#!/usr/bin/env bash
# settings-apply-check: the GUI's apply path over real HTTP (docs/settings-api.md, design settings-lane 5.2 to 5.4).
#
#   bench/settings-apply-check.sh                    stub engine, CPU, ports 18481 and 18482
#   bench/settings-apply-check.sh --real MODEL.gguf  the same save and restart through tools/baro serve with a real model:
#                                                    BARO_TMAX 16384 -> 32768 read back from /health limits.tmax (GPU: queue it with
#                                                    gpu-wait run --timeout S --vram G -- env HOME=$HOME PATH=$PATH bash -c '...')
#
# Stub mode starts the supervisor (tools/baro-settings.sh) over a stand-in for `tools/baro serve` that execs baro-serve with
# serve/tests/stub_engine.sh and refuses to start when BARO_TMAX is 20000 (the forced bad start). Needs serve/target/release/baro-serve.
# Every verdict is read back from the server (GET /v1/settings, /health), never from the value that was sent.
# A step that cannot run is a FAIL, not a skip. Exit 0 only after the last check passed and the servers are gone.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bs=$here/serve/target/release/baro-serve
sup=$here/tools/baro-settings.sh
port=18481
port2=18482

fail() { echo "FAIL $1: $2" >&2; exit 1; }

stub_start() {
  local p=8080 a=() x
  while [ $# -gt 0 ]; do
    case $1 in --port) p=$2; shift 2 ;; *) shift ;; esac
  done
  echo "stub-start: BARO_TMAX=${BARO_TMAX:-unset} BARO_SPEC=${BARO_SPEC:-unset} serve arguments ${BARO_SERVE_ARGS_JSON:-none}"
  if [ "${BARO_TMAX:-}" = 20000 ]; then echo "stub-start: BARO_TMAX=20000 is the marker value: refusing to start" >&2; exit 1; fi
  a=(--engine "$here/serve/tests/stub_engine.sh" --pack "$here/.work/engine-pack-q4" --port "$p")
  if [ -n "${BARO_SERVE_ARGS_JSON:-}" ]; then
    while IFS= read -r x; do a+=("$x"); done < <(jq -r '.[]' <<<"$BARO_SERVE_ARGS_JSON")
  fi
  exec "$bs" "${a[@]}"
}

if [ "${1:-}" = --stub-start ]; then shift; stub_start "$@"; fi

mode=stub
model=""
if [ "${1:-}" = --real ]; then
  mode=real
  model=${2:-}
  [ -f "$model" ] || fail args "--real needs a model file (got '${model}')"
  model=$(readlink -f "$model")
elif [ $# -gt 0 ]; then
  fail args "usage: settings-apply-check.sh [--real MODEL.gguf]"
fi

for t in jq curl ss setsid; do command -v "$t" >/dev/null 2>&1 || fail deps "$t is not installed"; done
[ -x "$bs" ] || fail build "$bs is missing: cargo build --release --manifest-path serve/Cargo.toml"
[ -d "$here/.work/engine-pack-q4" ] || [ "$mode" = real ] || fail fixture "$here/.work/engine-pack-q4 is missing (the stub engine ignores it, baro-serve wants a path)"
for p in $port $port2; do
  [ -z "$(ss -Htln "sport = :$p")" ] || fail ports "port $p is already in use"
done

dir=$here/.work/settings-check-$$
rm -rf "$dir"; mkdir -p "$dir"
file=$dir/settings.json
export BARO_SETTINGS_FILE=$file
sup_pid=""
srv2_pid=""
checks=0
code=""
body=""

cleanup() {
  local p
  for p in $sup_pid $srv2_pid; do
    if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" 2>/dev/null || true; fi
  done
  for p in $sup_pid $srv2_pid; do
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      kill -0 "$p" 2>/dev/null || break
      sleep 1
    done
  done
}
trap cleanup EXIT

ok() { checks=$((checks + 1)); echo "ok   $*"; }
bad() { echo "FAIL check: $*" >&2; echo "     last answer: $code $(printf %s "$body" | head -c 300)" >&2; exit 1; }

# req PORT METHOD PATH [DATA [curl args...]]: sets $code and $body
req() {
  local p=$1 m=$2 path=$3 d=${4-} out
  shift $(( $# < 4 ? $# : 4 ))
  if [ -n "$d" ]; then
    out=$(curl -s -m 30 -X "$m" -o "$dir/body" -w '%{http_code}' -H 'Content-Type: application/json' -d "$d" "$@" "http://127.0.0.1:$p$path") || out=000
  else
    out=$(curl -s -m 30 -X "$m" -o "$dir/body" -w '%{http_code}' "$@" "http://127.0.0.1:$p$path") || out=000
  fi
  code=$out
  body=$(cat "$dir/body" 2>/dev/null || true)
}

jt() { jq -e "$1" <<<"$body" >/dev/null 2>&1 || bad "$2"; }

listener_pid() {
  local out
  out=$(ss -Htlnp "sport = :$1" 2>/dev/null || true)
  if [[ $out =~ pid=([0-9]+) ]]; then echo "${BASH_REMATCH[1]}"; fi
}

health_ok() {
  local st
  st=$(curl -s -m 2 "http://127.0.0.1:$1/health" 2>/dev/null | jq -r '.status // empty' 2>/dev/null || true)
  [ "$st" = ok ]
}

# wait_up PORT SECONDS [OLD_PID]: /health ok, from a process other than OLD_PID
wait_up() {
  local t0=$SECONDS pid
  while [ $((SECONDS - t0)) -le "$2" ]; do
    if [ -n "$sup_pid" ] && ! kill -0 "$sup_pid" 2>/dev/null; then
      tail -n 12 "$dir/supervisor.log" >&2
      fail supervisor "the supervisor exited while waiting for $1 (log: $dir/supervisor.log)"
    fi
    pid=$(listener_pid "$1")
    if [ -n "$pid" ] && [ "$pid" != "${3:-0}" ] && health_ok "$1"; then return 0; fi
    sleep 0.5
  done
  return 1
}

# wait_applied SECONDS: GET /v1/settings shows an applied block (the supervisor writes it up to a poll after /health says ok)
wait_applied() {
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -le "$1" ]; do
    req $port GET /v1/settings
    if jq -e '.applied != null' <<<"$body" >/dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  return 1
}

post() { req $port POST /v1/settings "$@"; }

up_limit=120
if [ "$mode" = real ]; then
  up_limit=1500
  export BARO_APPLY_TIMEOUT_S=$up_limit
  export BARO_BRAIN_ASK=/nonexistent  # no owner-only brain_ask tool loop in a user-path check (docs/rules.md 2026-12-02)
  chat_ok='(.choices[0].message.content | test("Paris")) and .choices[0].finish_reason == "stop"'
  printf '{"version":1,"saved_at":null,"values":{"BARO_TMAX":"16384"},"args":{}}\n' > "$file"
  start=("$here/tools/baro" serve "$model" --port $port)
  echo "real mode: $model, saved BARO_TMAX=16384 before the first start"
else
  start=("$here/bench/settings-apply-check.sh" --stub-start --port $port)
fi

echo "== start the supervisor over: ${start[*]}"
setsid "$sup" serve-supervised "${start[@]}" > "$dir/supervisor.log" 2>&1 &
sup_pid=$!
wait_up $port $up_limit || { tail -n 20 "$dir/supervisor.log" >&2; fail start "no ok from /health on $port within ${up_limit}s (log: $dir/supervisor.log)"; }
ok "the supervisor's first start answers /health ok (pid $(listener_pid $port))"
pid0=$(listener_pid $port)

echo "== GET shape"
wait_applied 20 || bad "no applied block after the first start"
req $port GET /v1/settings
[ "$code" = 200 ] || bad "GET /v1/settings is not 200"
jt '.version == 1 and (.data_hash | test("^[0-9a-f]{16}$"))' "version 1 and a 16 hex digit data_hash"
jt '.write.enabled == true and .restart.mode == "relaunch" and (.restart.command | length) >= 4 and (.restart.command[0] | endswith("tools/baro-settings.sh")) and .restart.command[1] == "serve-supervised"' "write on, restart mode relaunch, command starts with the supervisor"
jt ".file == \"$file\"" "file is the BARO_SETTINGS_FILE of this run"
jt '(.env | type) == "object" and (.engine.state == "idle") and (.engine.alive == true) and .saved.values != null and .saved.args != null' "env object, engine idle and alive, saved block"
jt '.applied != null and .last_error == null' "applied present (written by the supervisor for this pid), no last_error"
jt ".pid == $pid0" "pid is the process on the port"
ok "GET /v1/settings has the shape of design 5.1"
if [ "$mode" = stub ]; then
  hash=$(jq -r .data_hash <<<"$body")
  req $port GET /web/settings-data.json
  cmp -s "$dir/body" "$here/serve/web/settings-data.json" || bad "/web/settings-data.json differs from serve/web/settings-data.json (the list is embedded at build time: cargo build --release --manifest-path serve/Cargo.toml)"
  ok "GET /web/settings-data.json is the committed file byte for byte (data_hash $hash)"
else
  req $port GET /health
  [ "$(jq -r .limits.tmax <<<"$body")" = 16384 ] || bad "before the apply, /health limits.tmax is not 16384"
  ok "real engine: /health limits.tmax = 16384 before the apply (the saved value, read back from the engine)"
fi

echo "== refused requests write nothing"
if [ "$mode" = real ]; then cp "$file" "$dir/before.json"; fi
post '{"values":{"BARO_TMAX":"100"}}'
[ "$code" = 400 ] || bad "BARO_TMAX 100 (below the 16384 floor) is not a 400"
jt '.error.type == "invalid_setting" and .error.key == "BARO_TMAX"' "the 400 names type invalid_setting and key BARO_TMAX"
post '{"values":{"BARO_NO_SUCH_KEY":"1"}}'
[ "$code" = 400 ] || bad "an unknown key is not a 400"
post '{"values":{"sampling.temperature":"0.5"}}'
[ "$code" = 400 ] || bad "a request-kind key is not a 400"
jt '.error.message | test("per chat")' "a request-kind key says it is set per chat"
if [ "$mode" = stub ]; then
  [ ! -e "$file" ] || bad "a refused request created $file"
  ok "bad value, unknown key and request-kind key answer 400 and no settings file exists"
else
  cmp -s "$file" "$dir/before.json" || bad "a refused request changed $file"
  ok "bad value, unknown key and request-kind key answer 400 and the file is unchanged"
fi

echo "== apply: save and restart"
if [ "$mode" = stub ]; then
  post '{"values":{"BARO_TMAX":"24576","BARO_SPEC":"false"},"args":{"--parallel":"2"},"restart":true}'
else
  post '{"values":{"BARO_TMAX":"32768"},"restart":true}'
fi
[ "$code" = 200 ] || bad "POST with restart is not 200"
jt '.restart == "scheduled" and (.changed | length) >= 1' "the answer says restart scheduled with a changed list"
ok "POST {values, restart:true} answers 200 scheduled (changed: $(jq -c .changed <<<"$body"))"
wait_up $port $up_limit "$pid0" || { tail -n 30 "$dir/supervisor.log" >&2; fail apply "the port did not come back with a new process within ${up_limit}s"; }
pid1=$(listener_pid $port)
ok "the port answers again from a new process ($pid0 -> $pid1)"
wait_applied 30 || bad "no applied block after the restart"
if [ "$mode" = stub ]; then
  jt '.saved.values.BARO_TMAX == "24576" and .saved.values.BARO_SPEC == "0" and .saved.args["--parallel"] == "2"' "saved holds what was sent (bool stored as 0)"
  jt '.applied.values.BARO_TMAX == "24576" and .applied.values.BARO_SPEC == "0" and .applied.args["--parallel"] == "2"' "applied equals what was sent"
  jt '.env.BARO_TMAX == "24576" and .env.BARO_SPEC == "0"' "env holds the values this process runs with"
  jt '.last_error == null' "no last_error after a good apply"
  ok "after the restart GET shows saved = applied = sent and env holds BARO_TMAX 24576, BARO_SPEC 0"
  grep -q 'serve arguments \["--parallel","2"\]' "$dir/supervisor.log" || bad "the stub start did not receive --parallel 2 through BARO_SERVE_ARGS_JSON"
  ok "the serve argument reached the start command through BARO_SERVE_ARGS_JSON"
else
  jt '.applied.values.BARO_TMAX == "32768" and .env.BARO_TMAX == "32768" and .last_error == null' "applied and env hold 32768, no last_error"
  req $port GET /health
  [ "$(jq -r .limits.tmax <<<"$body")" = 32768 ] || bad "after the apply, /health limits.tmax is not 32768"
  ok "real engine: /health limits.tmax = 32768 after the apply (read back from the engine, not from the value sent)"
fi

if [ "$mode" = real ]; then
  echo "== one chat request at max_tokens 16000 on the applied server"
  # A known-bad answer first: the verdict below must be able to fail (docs/rules.md 2026-12-02, weak user-path check).
  code=200; body='{"choices":[{"finish_reason":"length","message":{"content":"I can help with that."}}]}'
  if jq -e "$chat_ok" <<<"$body" >/dev/null 2>&1; then bad "the chat verdict passes an answer without Paris that ended on length"; fi
  req $port POST /v1/chat/completions '{"messages":[{"role":"user","content":"What is the capital of France? Answer with one word."}],"max_tokens":16000,"temperature":0}' -m 600
  [ "$code" = 200 ] || bad "chat completion after the apply is not 200"
  jt "$chat_ok" "the chat answer names Paris and ends with finish_reason stop"
  ok "real engine: a chat request with max_tokens 16000 answers Paris with finish_reason stop after the apply ($(jq -c '.usage // {}' <<<"$body"))"
fi

if [ "$mode" = stub ]; then
  echo "== forced bad start: rollback"
  cp "$file" "$dir/good.json"
  post '{"values":{"BARO_TMAX":"20000"},"restart":true}'
  [ "$code" = 200 ] || bad "POST of the marker value is not 200"
  wait_up $port $up_limit "$pid1" || { tail -n 30 "$dir/supervisor.log" >&2; fail rollback "the port did not come back within ${up_limit}s"; }
  wait_applied 30 || bad "no applied block after the rollback"
  jt '.last_error != null and (.last_error | test("marker value"))' "last_error is set and names the marker"
  jt '.saved.values.BARO_TMAX == "24576" and .applied.values.BARO_TMAX == "24576" and .env.BARO_TMAX == "24576"' "the server is back on the previous values"
  ok "a start that fails rolls back: the server is on BARO_TMAX 24576 again and last_error is set"
  [ -s "$file.error" ] || bad "FILE.error is empty"
  ok "FILE.error holds the reason ($(head -c 90 "$file.error" | head -n 1))"
  [ "$(jq -r .values.BARO_TMAX "$file.failed" 2>/dev/null || true)" = 20000 ] || bad "FILE.failed does not hold the settings that failed"
  [ ! -e "$file.prev" ] || bad "FILE.prev is still there after the rollback"
  ok "FILE.failed keeps the settings that did not come up and the rollback target is used up"
  pid2=$(listener_pid $port)

  echo "== a bad value saved without a restart, then a bare restart: the target is the running configuration"
  post '{"values":{"BARO_TMAX":"20000"}}'
  [ "$code" = 200 ] || bad "a save without a restart is not 200"
  jt '.restart == "not_requested" and .changed == ["BARO_TMAX"]' "saved, restart not requested"
  [ ! -e "$file.prev" ] || bad "a save without a restart wrote a rollback target"
  post '{"restart":true}'
  [ "$code" = 200 ] || bad "a bare restart is not 200"
  jt '.restart == "scheduled" and (.changed | length) == 0' "restart scheduled, nothing changed"
  wait_up $port $up_limit "$pid2" || { tail -n 30 "$dir/supervisor.log" >&2; fail rollback2 "the port did not come back within ${up_limit}s"; }
  wait_applied 30 || bad "no applied block after the second rollback"
  jt ".pid != $pid2" "GET answers from a new process"
  jt '.last_error != null and .saved.values.BARO_TMAX == "24576" and .applied.values.BARO_TMAX == "24576" and .env.BARO_TMAX == "24576" and .applied.args["--parallel"] == "2"' "back on what the server ran with"
  ok "a value saved earlier and applied by a bare restart rolls back to what the server ran with (24576), not to the file before the last save"

  echo "== a good apply clears the old error before the new server answers"
  pid3=$(listener_pid $port)
  post '{"values":{"BARO_SPEC":"true"},"restart":true}'
  [ "$code" = 200 ] || bad "POST BARO_SPEC with restart is not 200"
  wait_up $port $up_limit "$pid3" || { tail -n 30 "$dir/supervisor.log" >&2; fail apply2 "the port did not come back within ${up_limit}s"; }
  req $port GET /v1/settings
  jt '.last_error == null' "the first answer of the new server carries no error of the earlier apply"
  wait_applied 30 || bad "no applied block after the good apply"
  jt '.applied.values.BARO_SPEC == "1" and .last_error == null' "applied holds BARO_SPEC 1"
  [ ! -e "$file.failed" ] || bad "FILE.failed outlived a good apply"
  ok "after a good apply last_error is null from the first answer on, and FILE.failed is gone"

  echo "== a secret is saved and never shown; locked keys are refused"
  post '{"values":{"BARO_STATE_HMAC_KEY":"s3cr3t-check"}}'
  [ "$code" = 200 ] || bad "saving a secret is not 200"
  jt '.saved.values.BARO_STATE_HMAC_KEY == "(hidden)"' "the POST answer shows the mask"
  if grep -q s3cr3t-check "$dir/body"; then bad "the POST answer holds the secret"; fi
  req $port GET /v1/settings
  jt '.saved.values.BARO_STATE_HMAC_KEY == "(hidden)"' "GET shows the mask"
  if grep -q s3cr3t-check "$dir/body"; then bad "GET holds the secret"; fi
  [ "$(jq -r .values.BARO_STATE_HMAC_KEY "$file")" = s3cr3t-check ] || bad "the file does not hold the secret"
  [ "$(stat -c %a "$file")" = 600 ] || bad "the saved file is not mode 600"
  post '{"values":{"BARO_STATE_HMAC_KEY":"(hidden)"}}'
  [ "$code" = 400 ] || bad "the mask sent as a value is not a 400"
  post '{"values":{"BARO_STATE_HMAC_KEY":null}}'
  [ "$code" = 200 ] || bad "removing the secret is not 200"
  for k in BARO_SETTINGS_WRITE BARO_SETTINGS_FILE BARO_WEB_DIR BARO_PACK BARO_RELAUNCH; do
    post "{\"values\":{\"$k\":\"1\"}}"
    [ "$code" = 400 ] || bad "locked key $k is not a 400"
    jt '.error.message | test("locked")' "$k says locked"
  done
  ok "a secret reads (hidden) in every answer while the mode 600 file holds it; five locked keys answer 400"

  echo "== 403: foreign Origin, rebound Host, form post"
  cksum "$file" > "$dir/sum.before"
  post '{"values":{"BARO_TMAX":"28672"}}' -H 'Origin: http://evil.example'
  [ "$code" = 403 ] || bad "a foreign Origin is not 403"
  jt '.error.type == "bad_origin"' "type bad_origin"
  post '{"values":{"BARO_TMAX":"28672"}}' -H 'Host: evil.example'
  [ "$code" = 403 ] || bad "a rebound Host is not 403"
  req $port POST /v1/settings '' -H 'Content-Type: text/plain' --data-raw '{"values":{"BARO_TMAX":"28672"}}'
  [ "$code" = 415 ] || bad "a text/plain post is not 415"
  cksum "$file" > "$dir/sum.after"
  cmp -s "$dir/sum.before" "$dir/sum.after" || bad "a refused post changed the file"
  ok "foreign Origin 403, rebound Host 403, text/plain 415; the file is unchanged"
  post '{"values":{"BARO_TMAX":"28672"}}' -H "Origin: http://127.0.0.1:$port"
  [ "$code" = 200 ] || bad "a same-origin post is not 200"
  post '{"values":{"BARO_TMAX":"24576"}}'
  ok "a same-origin post is accepted (and put back)"

  echo "== engine-less and LAN-bound servers"
  BARO_SETTINGS_FILE=$dir/other.json setsid "$bs" --audio-only --port $port2 > "$dir/audio.log" 2>&1 &
  srv2_pid=$!
  wait_up $port2 60 || fail audio "the audio-only server did not answer on $port2 (log: $dir/audio.log)"
  req $port2 GET /v1/settings
  jt '.restart.mode == "none" and .engine.alive == false and .engine.tmax == null' "audio-only: GET works, restart mode none, no engine"
  post_b() { req $port2 POST /v1/settings "$@"; }
  post_b '{"values":{"BARO_TMAX":"24576"},"restart":true}'
  [ "$code" = 409 ] || bad "restart on an engine-less server is not 409"
  jt '.error.type == "restart_unavailable"' "type restart_unavailable"
  [ ! -e "$dir/other.json" ] || bad "a refused restart wrote a file"
  ok "audio-only server: GET works, restart mode none, POST restart 409 restart_unavailable, nothing written"
  kill -TERM "$srv2_pid"; wait "$srv2_pid" 2>/dev/null || true; srv2_pid=""
  BARO_SETTINGS_FILE=$dir/lan.json setsid "$bs" --audio-only --host 0.0.0.0 --port $port2 > "$dir/lan.log" 2>&1 &
  srv2_pid=$!
  wait_up $port2 60 || fail lan "the 0.0.0.0 server did not answer on $port2 (log: $dir/lan.log)"
  req $port2 GET /v1/settings
  jt '.write.enabled == false and (.write.reason | test("not loopback"))' "a non-loopback bind reports writes off with the reason"
  post_b '{"values":{"BARO_TMAX":"24576"}}'
  [ "$code" = 403 ] || bad "POST to a non-loopback bind is not 403"
  jt '.error.type == "settings_write_disabled"' "type settings_write_disabled"
  [ ! -e "$dir/lan.json" ] || bad "a refused write created a file"
  ok "non-loopback bind: GET says writes off, POST 403 settings_write_disabled, nothing written"
  kill -TERM "$srv2_pid"; wait "$srv2_pid" 2>/dev/null || true; srv2_pid=""
fi

echo "== stop"
kill -TERM "$sup_pid"
for _ in $(seq 1 30); do kill -0 "$sup_pid" 2>/dev/null || break; sleep 1; done
if kill -0 "$sup_pid" 2>/dev/null; then fail stop "the supervisor did not stop on TERM"; fi
sup_pid=""
[ -z "$(ss -Htln "sport = :$port")" ] || fail stop "port $port still has a listener after the stop"
ok "TERM to the supervisor ended the chain and freed port $port"

if [ "$mode" = stub ]; then
  echo "== a start from a terminal that fails stops; it never falls back to an old file"
  printf '{"version":1,"saved_at":null,"values":{"BARO_TMAX":"20000"},"args":{}}\n' > "$file"
  printf '{"version":1,"saved_at":null,"values":{"BARO_TMAX":"24576"},"args":{},"pid":1}\n' > "$file.prev"
  cksum "$file" > "$dir/sum.before"
  rc=0
  timeout 60 "$sup" serve-supervised "${start[@]}" > "$dir/terminal.log" 2>&1 || rc=$?
  [ "$rc" = 1 ] || { tail -n 8 "$dir/terminal.log" >&2; fail terminal "the supervisor exit code is $rc, expected 1"; }
  grep -q 'FAIL start: ' "$dir/terminal.log" || fail terminal "no FAIL start line in $dir/terminal.log"
  cksum "$file" > "$dir/sum.after"
  cmp -s "$dir/sum.before" "$dir/sum.after" || fail terminal "the failed start changed the saved file"
  [ -z "$(ss -Htln "sport = :$port")" ] || fail terminal "port $port has a listener after the failed start"
  ok "a failed start from a terminal exits 1 with FAIL start and leaves the saved file as it is (a stale FILE.prev is ignored)"
fi
rm -rf "$dir"
echo "PASS settings-apply-check ($mode): $checks checks"
