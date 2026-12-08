#!/usr/bin/env bash
# metis-mix400: corpus of the 400M-token Metis round (prereg docs/plans/2026-11-20-metis-400m-prereg.md).
#   metis-mix400.sh OUT.u16   = wiki6g.q.u16 ids [100M, 430M) + the proto2 mix (.work/proto2/mix.u16, last: its tail is
#   inside the held-out 1%, so llama-perplexity on .work/proto2-gate/tail.txt compares with proto2).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$(dirname "$0")/../.."
O=${1:?OUT.u16}; W=.work/tokq/wiki6g.q.u16; P=.work/proto2/mix.u16
[ -s "$W" ] && [ -s "$P" ] || fail input "need $W and $P"
{ dd if="$W" iflag=skip_bytes,count_bytes skip=200000000 count=660000000 status=none; cat "$P"; } > "$O.part"
n=$(( $(stat -c %s "$O.part") / 2 )); [ "$n" -eq $((330000000 + $(stat -c %s "$P") / 2)) ] || fail size "$n ids"
mv "$O.part" "$O"; echo "DONE $O $n ids"
