#!/usr/bin/env bash
# Engine wrapper for bench/q4x-gtt-trace.sh: the same q4x run under rocprofv3's memory allocation trace.
# env Q4X_REAL (engine binary) and PROF_DIR (one subdirectory per run is created); args are the engine's.
set -euo pipefail
d="${PROF_DIR:?PROF_DIR}/$(date +%s%N)"; mkdir -p "$d"
exec rocprofv3 --memory-allocation-trace -f csv -d "$d" -o t -- "${Q4X_REAL:?Q4X_REAL}" "$@"
