#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$BARO_ROOT"

# Persistent BARO_SERVE session (model loaded once, prompt/KV prefix reuse).
# OpenAI wrapper is separate; this is the raw q4x serve protocol used by tools/q4x_mcp_loop.mojo.
exec gpu-wait run --exclusive --mem 16 --timeout 3600 -- \
  bash -c "export BARO_SERVE=1 BARO_PACK='$BARO_MODEL' Q4X_DEVARG=$Q4X_DEVARG Q4X_WARM=$BARO_WARM Q4X_WARM_PCT=$BARO_WARM_PCT Q4X_TMAX=$BARO_TMAX Q4X_SPEC=$BARO_SPEC Q4X_PREFILL=$Q4X_PREFILL Q4X_CHUNK=$Q4X_CHUNK Q4X_LOOP_DIR=$Q4X_LOOP_DIR Q4X_LOOP_MIX=$Q4X_LOOP_MIX; exec '$BARO_ENGINE'"
