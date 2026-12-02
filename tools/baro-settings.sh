#!/usr/bin/env bash
# baro-settings: start a server with the saved settings and roll back a start that does not come up (docs/settings-api.md).
#
#   tools/baro-settings.sh serve-supervised CMD ARG...   CMD ARG... is the plain start, e.g. tools/baro serve MODEL.gguf --port 8080
#   tools/baro-settings.sh show                          the saved settings, one per line, with their kind
#
# FILE is $BARO_SETTINGS_FILE (default ~/.config/baro/settings.json); the web page writes it through POST /v1/settings.
# Beside it: FILE.prev (during an apply: what the server ran with, the rollback target), FILE.applied (what the running
# server was started with, plus its pid), FILE.error (why the last apply was rolled back), FILE.failed (the settings
# that did not come up), FILE.log (output of the last supervised start).
# A plain `tools/baro serve` never reads FILE; only this script does.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
data=$here/serve/web/settings-data.json
file=${BARO_SETTINGS_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/baro/settings.json}
log=$file.log

fail() { echo "FAIL $1: $2" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail deps "$1 is not installed"; }

declare -A kind lock argt secret
load_data() {
  [ -f "$data" ] || fail data "$data is missing"
  jq -e '.settings and .serve_args' "$data" >/dev/null || fail data "$data is not the settings list"
  local k kd l t s
  while IFS=$'\t' read -r k kd l s; do kind[$k]=$kd; lock[$k]=$l; secret[$k]=$s; done < <(jq -r '.settings[] | [.key, .kind, (if .lock == "" then "-" else .lock end), (if .secret then 1 else 0 end)] | @tsv' "$data")
  while IFS=$'\t' read -r k t; do argt[$k]=$t; done < <(jq -r '.serve_args[] | [.flag, .type] | @tsv' "$data")
}

check_file() {
  jq -e '(.values | type) == "object" and (.args | type) == "object"' "$file" >/dev/null 2>&1 || fail file "$file is not a settings file"
}

show() {
  need jq
  [ -f "$file" ] || { echo "no saved settings ($file does not exist)"; return 0; }
  load_data
  check_file
  local k v n=0
  while IFS= read -r k; do
    v=$(jq -r --arg k "$k" '.values[$k]' "$file")
    if [ "${secret[$k]:-0}" = 1 ]; then v="(hidden)"; fi
    printf '%s=%s (%s)\n' "$k" "$v" "${kind[$k]:-not in the list}"
    n=$((n + 1))
  done < <(jq -r '.values | keys[]' "$file")
  while IFS= read -r k; do
    printf '%s %s (serve argument)\n' "$k" "$(jq -r --arg k "$k" '.args[$k]' "$file")"
    n=$((n + 1))
  done < <(jq -r '.args | keys[]' "$file")
  [ "$n" -gt 0 ] || echo "no saved settings"
}

exported=()
# Put FILE into this process's environment: build settings become one -D flag word for tools/baro, serve arguments one JSON
# array, every other kind an exported variable. Values are read one key at a time and never pass through a shell parser.
apply_file() {
  local k v kd dflags="" sargs=()
  unset BARO_EXTRA_DFLAGS BARO_SERVE_ARGS_JSON
  exported=()
  [ -f "$file" ] || return 0
  check_file
  while IFS= read -r k; do
    [ -n "${kind[$k]+x}" ] || fail key "$k is not a setting"
    kd=${kind[$k]}
    [ "$kd" != request ] || fail key "$k is a request field: it is set per chat, not at start"
    [ "${lock[$k]}" = - ] || fail key "$k is locked (${lock[$k]}): the launcher sets it"
    [[ $k =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || fail key "$k is not a valid variable name"
    v=$(jq -r --arg k "$k" '.values[$k]' "$file")
    if [ "$kd" = build ]; then
      [[ $v =~ ^[A-Za-z0-9._/:+-]+$ ]] || fail key "$k: a build value may hold only letters, digits and . _ / : + -"
      dflags+="${dflags:+ }-D $k=$v"
    else
      export "$k=$v"
    fi
    exported+=("$k")
  done < <(jq -r '.values | keys[]' "$file")
  while IFS= read -r k; do
    [ -n "${argt[$k]+x}" ] || fail arg "$k is not a serve argument"
    v=$(jq -r --arg k "$k" '.args[$k]' "$file")
    if [ "${argt[$k]}" = bool ]; then
      if [ "$v" = 1 ]; then sargs+=("$k"); fi
    else
      sargs+=("$k" "$v")
    fi
  done < <(jq -r '.args | keys[]' "$file")
  if [ -n "$dflags" ]; then export BARO_EXTRA_DFLAGS=$dflags; fi
  if [ "${#sargs[@]}" -gt 0 ]; then BARO_SERVE_ARGS_JSON=$(jq -cn '$ARGS.positional' --args -- "${sargs[@]}"); export BARO_SERVE_ARGS_JSON; fi
}

child=""
stopping=0
on_signal() {
  stopping=1
  if [ -n "$child" ]; then kill -TERM -- "-$child" 2>/dev/null || true; fi
}

stop_child() {
  [ -n "$child" ] || return 0
  kill -TERM -- "-$child" 2>/dev/null || true
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$child" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL -- "-$child" 2>/dev/null || true
}

# True when the process that answers on $port is $1 itself (a stray server on the port must not pass for the new one).
listener_is() {
  command -v ss >/dev/null 2>&1 || return 0
  local out
  out=$(ss -Htlnp "sport = :$port" 2>/dev/null || true)
  [[ $out == *"pid=$1,"* ]]
}

why=""
wait_up() {
  local t0=$SECONDS body st limit=${BARO_APPLY_TIMEOUT_S:-900}
  while :; do
    if ! kill -0 "$1" 2>/dev/null; then why="the server process exited"; return 1; fi
    if [ $((SECONDS - t0)) -gt "$limit" ]; then why="/health did not say ok within ${limit}s"; return 1; fi
    body=$(curl -s -m 2 "http://${host_arg:-${BARO_HOST:-127.0.0.1}}:$port/health" 2>/dev/null || true)
    st=$(jq -r '.status // empty' <<<"$body" 2>/dev/null || true)
    if [ "$st" = ok ] && listener_is "$1"; then return 0; fi
    sleep 0.5
  done
}

write_applied() {
  local tmp=$file.applied.tmp
  (
    umask 077
    if [ -f "$file" ]; then jq --argjson pid "$child" '. + {pid: $pid}' "$file" > "$tmp"
    else jq -n --argjson pid "$child" '{version: 1, saved_at: null, values: {}, args: {}, pid: $pid}' > "$tmp"; fi
  )
  mv -f "$tmp" "$file.applied"
}

# The rollback target is FILE.prev, written by the server at an apply: what that server ran with, tagged with its pid. The
# server execs this script, so the pid is ours. Any other FILE.prev (an old one, none) is no target: a start from a terminal
# that fails stops with the reason and leaves the saved file as it is.
can_rollback() {
  [ -f "$file.prev" ] && [ "$(jq -r '.pid // 0' "$file.prev" 2>/dev/null || echo 0)" = "$$" ]
}

write_error_and_rollback() {
  local tmp=$file.rollback.tmp
  sleep 1  # the relaunch pipe is logged by the previous tee: let it flush before the tail is taken
  (
    umask 077
    { echo "$(date -Is) the new settings did not come up: $why"; echo "the settings that failed are kept in $file.failed"; echo "last 20 lines of $log:"; tail -n 20 "$log"; } > "$file.error"
    if [ -f "$file" ]; then cp "$file" "$file.failed"; fi
    jq 'del(.pid)' "$file.prev" > "$tmp"
  )
  mv -f "$tmp" "$file"
  rm -f "$file.prev"
}

serve_supervised() {
  [ $# -ge 1 ] || fail usage "serve-supervised CMD ARG..."
  need jq; need curl
  load_data
  local cmd=("$@") i relaunched=0 rollback=0 k rc
  port=8080
  host_arg=""  # --host of the start command wins over BARO_HOST, as in tools/baro
  for ((i = 0; i < ${#cmd[@]}; i++)); do
    if [ "${cmd[i]}" = --port ]; then port=${cmd[i + 1]:-8080}; fi
    if [ "${cmd[i]}" = --host ]; then host_arg=${cmd[i + 1]:-}; fi
  done
  mkdir -p "$(dirname "$file")"
  # The server execs this script at a restart, so the pid stays: a FILE.applied that names our own pid says this is a
  # relaunch. Its keys were exported by the supervisor that ran before; they leave the environment now, so a key removed
  # from FILE does not survive the exec. A relaunch also keeps writing into the same pipe, whose tee already logs it.
  if [ -f "$file.applied" ] && [ "$(jq -r '.pid // 0' "$file.applied" 2>/dev/null || echo 0)" = "$$" ]; then
    relaunched=1
    while IFS= read -r k; do
      if [[ $k =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then unset "$k"; fi
    done < <(jq -r '.values | keys[]' "$file.applied")
    echo "=== relaunch $(date -Is)" >> "$log"
  else
    : > "$log"
  fi
  trap on_signal TERM INT
  BARO_RELAUNCH=$(jq -cn '$ARGS.positional' --args -- "$here/tools/baro-settings.sh" serve-supervised "${cmd[@]}")
  export BARO_RELAUNCH BARO_SETTINGS_FILE=$file
  while :; do
    # An error of an earlier apply goes before the new server can answer: a page that polls the new server must read
    # only the error of this start.
    if [ "$rollback" = 0 ]; then rm -f "$file.error" "$file.failed"; fi
    apply_file
    echo "baro-settings: starting ${cmd[*]} (${#exported[@]} saved setting(s)${BARO_EXTRA_DFLAGS:+, build flags: $BARO_EXTRA_DFLAGS}${BARO_SERVE_ARGS_JSON:+, serve arguments: $BARO_SERVE_ARGS_JSON})"
    if [ "$relaunched" = 1 ]; then
      setsid "${cmd[@]}" &
    else
      setsid "${cmd[@]}" > >(tee -a "$log") 2>&1 &
    fi
    child=$!
    if wait_up "$child"; then
      write_applied
      rm -f "$file.prev"
      echo "baro-settings: up on port $port (pid $child)"
      break
    fi
    stop_child
    if [ "$stopping" = 1 ]; then exit 143; fi
    echo "baro-settings: start failed: $why" >&2
    if [ "$rollback" = 1 ]; then fail rollback "the previous settings did not come up either: $why (log: $log)"; fi
    can_rollback || fail start "$why; the saved settings are unchanged (log: $log)"
    write_error_and_rollback
    echo "baro-settings: rolled back to the previous settings (reason in $file.error)" >&2
    for k in "${exported[@]}"; do unset "$k"; done
    rollback=1
    echo "=== rollback $(date -Is)" >> "$log"
  done
  while :; do
    rc=0
    wait "$child" || rc=$?
    kill -0 "$child" 2>/dev/null || break
  done
  exit "$rc"
}

case ${1:-} in
  serve-supervised) shift; serve_supervised "$@" ;;
  show) show ;;
  -h | --help | "") sed -n '2,11p' "${BASH_SOURCE[0]}"; [ -n "${1:-}" ] || exit 2 ;;
  *) fail usage "unknown command $1 (serve-supervised, show)" ;;
esac
