#!/usr/bin/env bash
set -euo pipefail
# Standard Qwen plan loop (Mojo). Builds binary if missing.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/.work/qwen-plan-loop"
if [ ! -x "$BIN" ]; then
  echo "missing $BIN; build with: mojo build -I . -I serve -I tools -I kernels tools/qwen_plan_loop.mojo -o .work/qwen-plan-loop" >&2
  exit 2
fi
exec "$BIN" "$@"
