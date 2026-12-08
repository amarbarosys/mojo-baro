#!/usr/bin/env bash
# baro enable MODEL.gguf [--port N] [-- serve options] : keep `baro serve MODEL` running as a systemd user unit
# baro disable [--port N]                              : stop and remove it
# Unit: ~/.config/systemd/user/baro-<port>.service; logs: journalctl --user -u baro-<port>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
op=$1; shift
port=8080; model=""; extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --port) port=$2; shift 2;;
    --) shift; extra=("$@"); break;;
    *) [ -z "$model" ] && model=$(readlink -f "$1") || { echo "FAIL enable: unknown argument $1" >&2; exit 1; }; shift;;
  esac
done
unit=baro-$port
udir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
case $op in
enable)
  [ -n "$model" ] && [ -f "$model" ] || { echo "FAIL enable: usage: baro enable MODEL.gguf [--port N]" >&2; exit 1; }
  # build now, in the foreground, so a build error shows here and not in the journal
  "$here/tools/baro" serve "$model" --port "$port" --no-serve "${extra[@]}"
  mkdir -p "$udir"
  cat > "$udir/$unit.service" <<EOF
[Unit]
Description=mojo-baro server on port $port ($(basename "$model"))
After=network.target

[Service]
ExecStart=$here/tools/baro serve $model --port $port ${extra[*]}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now "$unit.service"
  for _ in $(seq 120); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health" || true)" = 200 ] && break
    sleep 1
  done
  if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health" || true)" = 200 ]; then
    echo "enabled: $unit (http://127.0.0.1:$port, starts at login; logs: journalctl --user -u $unit)"
  else
    echo "FAIL enable: $unit started but /health gave no 200 in 120 s; see: journalctl --user -u $unit -n 50" >&2; exit 1
  fi
  ;;
disable)
  systemctl --user disable --now "$unit.service" 2>/dev/null || true
  rm -f "$udir/$unit.service"; systemctl --user daemon-reload
  echo "disabled: $unit"
  ;;
*) echo "FAIL usage: baro enable MODEL.gguf [--port N] | baro disable [--port N]" >&2; exit 1;;
esac
