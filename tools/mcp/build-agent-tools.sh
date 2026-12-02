#!/usr/bin/env bash
# Build the two agent tool servers into .work/agent/: web-mcp and hercule-mcp.
# --plant also builds .work/agent/hercule-mcp-nomask (same source, -D HERCULE_NO_MASK=1: no secret masks), the planted
# defect of tools/mcp/test_agent_tools.sh. Log per server: .work/agent/<name>-build.log. Exit 1 with `FAIL build <name>`.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=.work/agent
mkdir -p "$OUT"
MOJO=./.venv/bin/mojo

build() { # $1 = name, $2 = source, rest = extra mojo args
  local name=$1 src=$2; shift 2
  rm -f "$OUT/$name"
  timeout 300 "$MOJO" build "$src" -I . -I face -I tools/mcp "$@" -o "$OUT/$name" > "$OUT/$name-build.log" 2>&1 \
    || { echo "FAIL build $name: see $OUT/$name-build.log"; exit 1; }
  [ -x "$OUT/$name" ] || { echo "FAIL build $name: no binary at $OUT/$name"; exit 1; }
  echo "built $OUT/$name"
}

build web-mcp tools/mcp/web_mcp.mojo
build hercule-mcp tools/mcp/hercule_mcp.mojo
if [ "${1:-}" = "--plant" ]; then
  build hercule-mcp-nomask tools/mcp/hercule_mcp.mojo -D HERCULE_NO_MASK=1
fi
