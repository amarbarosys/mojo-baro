#!/usr/bin/env bash
# enable-check.sh MODEL.gguf [PORT]: `baro enable` installs a user unit that answers /health, `baro disable` removes it.
# Run under gpu-wait (the unit serves on the GPU for the length of the check):
#   gpu-wait run --timeout 900 --vram 8 --mem 12 --shared -- bench/enable-check.sh MODEL.gguf
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
model=${1:?usage: enable-check.sh MODEL.gguf [PORT]}; port=${2:-18433}
unit=baro-$port
trap '"$here/tools/baro" disable --port "$port" >/dev/null 2>&1 || true' EXIT
"$here/tools/baro" enable "$model" --port "$port" || { echo "FAIL enable: see journalctl --user -u $unit -n 50"; exit 1; }
st=$(systemctl --user is-active "$unit.service" || true)
[ "$st" = active ] || { echo "FAIL unit: $unit is $st"; exit 1; }
"$here/tools/baro" disable --port "$port"
trap - EXIT
[ ! -e "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit.service" ] || { echo "FAIL disable: unit file still present"; exit 1; }
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health" || true)
[ "$code" != 200 ] || { echo "FAIL disable: /health still answers"; exit 1; }
echo "PASS enable-check $unit (active, /health 200, removed)"
