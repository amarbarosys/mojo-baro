#!/usr/bin/env bash
# The cua-linux desktop VM for agent mode (qemu, 4 vCPU, 8 GB). Wraps /home/mario/Projects/hardware/VMs/launch-cua-linux.sh.
#   cua-vm.sh start|status|stop
# start: under flock, refused under 16 GB available RAM, own session, pid file .work/agent/cua-vm.pid, log .work/agent/cua-vm.log.
# status: the HTTP code of http://127.0.0.1:13211/mcp (000 = the VM's MCP port is closed). 401 or 200 = the guest answers.
# Exit 0 = ok / answering, 1 = FAIL line / not answering.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=.work/agent
PIDFILE=$OUT/cua-vm.pid
LOG=$OUT/cua-vm.log
LAUNCH=${BARO_CUA_LAUNCH:-/home/mario/Projects/hardware/VMs/launch-cua-linux.sh}
URL=http://127.0.0.1:13211/mcp
MIN_KB=$((16 * 1024 * 1024))
mkdir -p "$OUT"

code() { curl -s -o /dev/null -w '%{http_code}' -m 3 "$URL" || true; }
alive() { [ -s "$PIDFILE" ] && [ -e "/proc/$(cat "$PIDFILE")" ]; }

case "${1:-}" in
  start)
    exec 9> "$OUT/cua-vm.lock"
    flock -n 9 || { echo "FAIL start: another cua-vm.sh holds the lock"; exit 1; }
    if alive; then echo "running pid $(cat "$PIDFILE") (qemu); MCP code $(code)"; exit 0; fi
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    [ "$avail" -ge "$MIN_KB" ] || { echo "FAIL start: $((avail / 1024)) MB available RAM, the VM needs 16 GB free first"; exit 1; }
    [ -x "$LAUNCH" ] || { echo "FAIL start: no launcher at $LAUNCH"; exit 1; }
    [ "$(code)" = 000 ] || { echo "FAIL start: port 13211 already answers and is not this script's VM"; exit 1; }
    rm -f "$PIDFILE"
    setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$PIDFILE" "$LAUNCH" < /dev/null > "$LOG" 2>&1 9>&- &
    for _ in $(seq 60); do
      alive || { echo "FAIL start: the launcher exited, see $LOG"; exit 1; }
      [ "$(code)" != 000 ] && break
      sleep 2
    done
    echo "started pid $(cat "$PIDFILE"); MCP code $(code) (000 = the guest is still booting, poll status)"
    ;;
  status)
    c=$(code)
    if [ "$c" = 000 ]; then echo "down (no answer on $URL)"; exit 1; fi
    echo "answering: HTTP $c on $URL$(alive && echo " pid $(cat "$PIDFILE")" || true)"
    ;;
  stop)
    exec 9> "$OUT/cua-vm.lock"
    flock -n 9 || { echo "FAIL stop: another cua-vm.sh holds the lock"; exit 1; }
    if ! alive; then echo "not running (no live pid file); nothing killed"; rm -f "$PIDFILE"; exit 0; fi
    pid=$(cat "$PIDFILE")
    [[ "$(tr '\0' ' ' < "/proc/$pid/cmdline")" == *"qemu-system"* ]] || { echo "FAIL stop: pid $pid is not a qemu process, not killed"; exit 1; }
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 100); do
      [ -e "/proc/$pid" ] || break
      sleep 0.2
    done
    if [ -e "/proc/$pid" ]; then kill -KILL -- "-$pid" 2>/dev/null || true; sleep 0.5; fi
    if [ -e "/proc/$pid" ]; then echo "FAIL stop: pid $pid still alive"; exit 1; fi
    rm -f "$PIDFILE"
    echo "stopped"
    ;;
  *)
    echo "usage: cua-vm.sh start|status|stop" >&2
    exit 2
    ;;
esac
