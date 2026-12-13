#!/usr/bin/env bash
# serve.sh start|stop PORT [server args...]: lane-built baro-serve + real engine under gpu-wait (BARO_TMAX >= 16384).
# env for the server goes in as FRONT_ENV="K=V K=V"; VRAM budget FRONT_VRAM (GB, default 9).
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$PWD
BIN=$ROOT/.work/feat/front/cargo/release/baro-serve
OUT=$ROOT/.work/feat/front
cmd=${1:?start|stop}; port=${2:?port}; shift 2
case $cmd in
start)
  [ -x "$BIN" ] || { echo "FAIL start: $BIN missing (cargo build --release with CARGO_TARGET_DIR=.work/feat/front/cargo)"; exit 1; }
  used=$(cat /sys/class/drm/card1/device/mem_info_vram_used); total=$(cat /sys/class/drm/card1/device/mem_info_vram_total)
  echo "vram used $((used / 1048576)) MiB of $((total / 1048576)) MiB before start"
  : > "$OUT/serve-$port.log"
  nohup gpu-wait run --shared --vram "${FRONT_VRAM:-9}" --mem "${FRONT_MEM:-16}" --timeout "${FRONT_TIMEOUT:-3000}" --cwd "$ROOT" -- \
    env BARO_TMAX=${BARO_TMAX:-16384} ${FRONT_ENV:-} "$BIN" --engine "$ROOT/.work/engine" --pack "$ROOT/.work/engine-pack-q4" --port "$port" "$@" \
    > "$OUT/serve-$port.log" 2>&1 &
  echo $! > "$OUT/serve-$port.gw.pid"
  for i in $(seq 1 900); do
    grep -q '^ready' "$OUT/serve-$port.log" && { pgrep -f -- "^$BIN .*--port $port( |\$)" > "$OUT/serve-$port.pid"; echo "ready after ${i}s, pid $(cat "$OUT/serve-$port.pid")"; exit 0; }
    kill -0 "$(cat "$OUT/serve-$port.gw.pid")" 2>/dev/null || { echo "FAIL start: gpu-wait job ended"; tail -5 "$OUT/serve-$port.log"; exit 1; }
    sleep 1
  done
  echo "FAIL start: not ready in 900 s"; exit 1 ;;
stop)
  [ -f "$OUT/serve-$port.pid" ] && kill "$(cat "$OUT/serve-$port.pid")" 2>/dev/null || true
  for i in $(seq 1 60); do kill -0 "$(cat "$OUT/serve-$port.gw.pid")" 2>/dev/null || break; sleep 1; done
  echo "stopped $port" ;;
esac
