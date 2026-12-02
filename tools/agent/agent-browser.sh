#!/usr/bin/env bash
# The agent browser: a headless Vivaldi with its own profile that agent mode drives through amarbaro-devtools.
# It is NOT the owner's browser (9333 and 9241 are the owner's logged-in profiles and are never touched).
#   agent-browser.sh start|status|stop
# Profile dir ${BARO_AGENT_DIR:-$HOME/.cache/baro/agent}/browser, CDP port 9261 on loopback, pid file next to the dir,
# own session (setsid) so stop reaches the whole process tree. Exit 0 = ok / running, 1 = FAIL line / stopped.
set -euo pipefail
PORT=9261
BASE=${BARO_AGENT_DIR:-$HOME/.cache/baro/agent}
DIR=$BASE/browser
PIDFILE=$BASE/browser.pid
LOG=$BASE/browser.log
BIN=${BARO_AGENT_BROWSER:-/opt/vivaldi/vivaldi-bin}

version() { curl -s -m 2 "http://127.0.0.1:$PORT/json/version" || true; }

mine() { # true when the pid file names a live process that is a debugging browser on OUR port
  local pid
  [ -s "$PIDFILE" ] || return 1
  pid=$(cat "$PIDFILE")
  [ -r "/proc/$pid/cmdline" ] || return 1
  [[ "$(tr '\0' ' ' < "/proc/$pid/cmdline")" == *"--remote-debugging-port=$PORT"* ]] || return 1
  return 0
}

case "${1:-}" in
  start)
    if mine; then echo "running pid $(cat "$PIDFILE") port $PORT"; exit 0; fi
    v=$(version)
    if [ -n "$v" ]; then echo "FAIL start: port $PORT already answers and is not started by this script (no matching pid file)"; exit 1; fi
    [ -x "$BIN" ] || { echo "FAIL start: no browser at $BIN"; exit 1; }
    mkdir -p "$DIR"; chmod 700 "$BASE" "$DIR"
    rm -f "$PIDFILE"
    setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$PIDFILE" "$BIN" --headless=new --remote-debugging-port=$PORT \
      --user-data-dir="$DIR" --no-first-run about:blank < /dev/null > "$LOG" 2>&1 &
    for _ in $(seq 100); do
      v=$(version)
      [ -n "$v" ] && break
      sleep 0.1
    done
    [ -n "$v" ] || { echo "FAIL start: no answer on port $PORT after 10 s, see $LOG"; exit 1; }
    echo "started pid $(cat "$PIDFILE") port $PORT dir $DIR"
    ;;
  status)
    v=$(version)
    if mine && [ -n "$v" ]; then
      echo "running pid $(cat "$PIDFILE") port $PORT $(jq -r '.Browser' <<<"$v")"
    elif [ -n "$v" ]; then
      echo "port $PORT answers but this script did not start it (no matching pid file)"; exit 1
    else
      echo "stopped"; exit 1
    fi
    ;;
  stop)
    if ! mine; then echo "not running (no pid file for port $PORT); nothing killed"; rm -f "$PIDFILE"; exit 0; fi
    pid=$(cat "$PIDFILE")
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 50); do
      [ -e "/proc/$pid" ] || break
      sleep 0.1
    done
    if [ -e "/proc/$pid" ]; then kill -KILL -- "-$pid" 2>/dev/null || true; sleep 0.3; fi
    if [ -e "/proc/$pid" ]; then echo "FAIL stop: pid $pid still alive"; exit 1; fi
    rm -f "$PIDFILE"
    echo "stopped"
    ;;
  *)
    echo "usage: agent-browser.sh start|status|stop" >&2
    exit 2
    ;;
esac
