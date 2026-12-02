#!/usr/bin/env bash
# amarbaro-devtools as an MCP server for agent mode, bound to the AGENT browser (port 9261) and nothing else.
# Starts the agent browser when it is not up, refuses to run when AMBARO_CDP_PORT or any argument names 9333 or 9241
# (the owner's logged-in browsers), exports AMBARO_CDP_PORT=9261, and rewrites the `port` argument of every tools/call to 9261
# on the way in, so a model that asks for 9333 lands on 9261. The profile pins `port` too (second layer).
# stdio, newline JSON-RPC, same as the server it wraps. Server: ${BARO_DEVTOOLS_MCP:-the amarbaro-devtools mcp_server.py}.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SERVER=${BARO_DEVTOOLS_MCP:-/home/mario/Projects/tools/amarbaro-devtools/mcp_server.py}
OWNER_PORTS=(9333 9241)

for p in "${OWNER_PORTS[@]}"; do
  [[ "${AMBARO_CDP_PORT:-}" != "$p" ]] || { echo "FAIL devtools-mcp: AMBARO_CDP_PORT=$p is the owner's browser" >&2; exit 1; }
  for a in "$@"; do
    [[ "$a" != *"$p"* ]] || { echo "FAIL devtools-mcp: argument names $p, the owner's browser" >&2; exit 1; }
  done
done
[ -f "$SERVER" ] || { echo "FAIL devtools-mcp: no server at $SERVER" >&2; exit 1; }
command -v jq >/dev/null || { echo "FAIL devtools-mcp: jq missing" >&2; exit 1; }

"$HERE/agent-browser.sh" start >&2
export AMBARO_CDP_PORT=9261
exec python3 "$SERVER" "$@" < <(jq -Rc --unbuffered 'fromjson? | if .method == "tools/call" then .params.arguments.port = 9261 else . end')
