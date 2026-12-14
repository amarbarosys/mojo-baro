#!/usr/bin/env bash
# Muse loop entry: gate -> wait healthy muse serve -> consolidation rounds -> score.
# Single source of truth: MUSE-PROTOCOL.md + muse_champion.env + ~/Brain/mojo/mojo-baro/muse-system-prompt.md
# Serve first (canonical): bench/qwen-harness-loop/serve_muse.sh  (profile serve = best verified).
set -uo pipefail
cd "$(dirname "$0")/../.."
source bench/qwen-harness-loop/muse_champion.env
export MUSE_SYSTEM_PROMPT="${MUSE_SYSTEM_PROMPT:-$HOME/Brain/mojo/mojo-baro/muse-system-prompt.md}"
bash bench/qwen-harness-loop/enforce_muse_gate.sh || exit 1
BASE="${MUSE_BASE:-http://127.0.0.1:${MUSE_PORT:-8095}}"
echo "waiting for muse at $BASE/health (profile=${MUSE_PROFILE:-serve} tmax=${MUSE_TMAX} dflash=${MUSE_DFLASH}) ..."
for i in $(seq 1 90); do curl -fsS "$BASE/health" >/dev/null 2>&1 && break; sleep 2; done
python3 bench/qwen-harness-loop/muse_sleep_loop.py
