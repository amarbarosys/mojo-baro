#!/usr/bin/env bash
# Engine stand-in for bench/ww.sh: runs a spark engine in serve mode with request lines from a file.
# bench/ww.sh KERNEL_REGEX bench/feat/spark/ww-serve.sh PACK OUT WRAP_ENGINE=ENGINE WRAP_REQ=REQFILE [K=V ...]
set -euo pipefail
: "${WRAP_ENGINE:?WRAP_ENGINE}" "${WRAP_REQ:?WRAP_REQ}"
exec env BARO_SERVE=1 "$WRAP_ENGINE" < "$WRAP_REQ"
