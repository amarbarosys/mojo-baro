#!/usr/bin/env bash
# serve.sh start|restarted|stop PORT [server args...]: lane-built baro-serve + real engine under gpu-wait
# (BARO_TMAX >= 16384). ONE gpu-wait job holds the card slot and supervises the server: when the server dies (the
# check kills it on purpose to test resume) the supervisor starts it again with the same arguments, so a restart does
# not queue behind other lanes a second time. Server env goes in as FRONT_ENV="K=V K=V"; VRAM FRONT_VRAM (GB, 9),
# RAM FRONT_MEM (GB, 16).
#   start      queue, wait for the first "ready" line, print the server pid
#   restarted  wait until the log holds one more "ready" line than before the kill, print the new pid
#   pid        print the server pid
#   stop       end the supervisor and the server
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$PWD
BIN=$ROOT/.work/feat/front/cargo/release/baro-serve
OUT=$ROOT/.work/feat/front
cmd=${1:?start|restarted|stop}; port=${2:?port}; shift 2
LOG=$OUT/serve-$port.log
ready_count() { grep -c '^ready' "$LOG" 2>/dev/null || true; }
server_pid() { ps -eo pid,args | awk -v b="$BIN" -v p="--port $port" '(index($0, b " ") || index($0, b ".real ")) && index($0, p) && !/awk/ {print $1; exit}'; }
wait_ready() { # wait_ready N: until N ready lines
  for i in $(seq 1 "${FRONT_WAIT:-3600}"); do
    [ "$(ready_count)" -ge "$1" ] && { echo "ready after ${i}s, server pid $(server_pid)"; return 0; }
    kill -0 "$(cat "$OUT/serve-$port.gw.pid")" 2>/dev/null || { echo "FAIL start: gpu-wait job ended"; tail -5 "$LOG"; return 1; }
    sleep 1
  done
  echo "FAIL start: not ready in ${FRONT_WAIT:-3600} s"; return 1
}
case $cmd in
start)
  [ -x "$BIN" ] || { echo "FAIL start: $BIN missing (cargo build --release with CARGO_TARGET_DIR=.work/feat/front/cargo)"; exit 1; }
  used=$(cat /sys/class/drm/card1/device/mem_info_vram_used); total=$(cat /sys/class/drm/card1/device/mem_info_vram_total)
  echo "vram used $((used / 1048576)) MiB of $((total / 1048576)) MiB before start"
  : > "$LOG"; rm -f "$OUT/serve-$port.stop"
  cat > "$OUT/supervise-$port.sh" <<EOF
#!/usr/bin/env bash
cd "$ROOT"
while [ ! -f "$OUT/serve-$port.stop" ]; do
  env BARO_TMAX=${BARO_TMAX:-16384} ${FRONT_ENV:-} "$BIN" --engine "$ROOT/.work/engine" --pack "$ROOT/.work/engine-pack-q4" --port "$port" $* >> "$LOG" 2>&1
  echo "supervisor: server exited with \$?" >> "$LOG"
  sleep 2
done
EOF
  setsid nohup gpu-wait run --shared --vram "${FRONT_VRAM:-9}" --mem "${FRONT_MEM:-16}" --timeout "${FRONT_TIMEOUT:-5400}" --cwd "$ROOT" -- bash "$OUT/supervise-$port.sh" > "$OUT/serve-$port.gw.log" 2>&1 &
  echo $! > "$OUT/serve-$port.gw.pid"
  wait_ready 1 ;;
pid) server_pid ;;
restarted) wait_ready "${1:?ready count}" ;;
stop)
  touch "$OUT/serve-$port.stop"
  pid=$(server_pid); [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  for i in $(seq 1 60); do kill -0 "$(cat "$OUT/serve-$port.gw.pid")" 2>/dev/null || break; sleep 1; done
  echo "stopped $port" ;;
esac
