#!/usr/bin/env bash
# Muse loop entry: gate -> wait healthy muse serve -> consolidation rounds -> score.
# Single source of truth: MUSE-PROTOCOL.md + muse_champion.env + ~/Brain/mojo/mojo-baro/muse-system-prompt.md
# Serve first (canonical): bench/qwen-harness-loop/serve_muse.sh  (profile serve = best verified).
set -uo pipefail
cd "$(dirname "$0")/../.."
source bench/qwen-harness-loop/muse_champion.env
export MUSE_SYSTEM_PROMPT="${MUSE_SYSTEM_PROMPT:-$HOME/Brain/mojo/mojo-baro/muse-system-prompt.md}"
export BRAIN_NET_AGENT="${BRAIN_NET_AGENT:-muse-loop}"
BN="$HOME/iTools/brain-net/brain-net"
TOPIC="mojo-baro:muse-sleep-loop"
if [ -x "$BN" ]; then
  "$BN" emit --agent "$BRAIN_NET_AGENT" --kind sense --topic "$TOPIC" --text "loop start profile=${MUSE_PROFILE:-serve}" >/dev/null || true
  "$BN" claim --agent "$BRAIN_NET_AGENT" --topic "$TOPIC" --ttl 1800 --text "muse sleep loop" >/dev/null || true
fi
bash bench/qwen-harness-loop/enforce_muse_gate.sh || { [ -x "$BN" ] && "$BN" emit --agent "$BRAIN_NET_AGENT" --kind pain --topic "$TOPIC" --text "gate failed" >/dev/null || true; exit 1; }
BASE="${MUSE_BASE:-http://127.0.0.1:${MUSE_PORT:-8095}}"
echo "waiting for muse at $BASE/health (profile=${MUSE_PROFILE:-serve} tmax=${MUSE_TMAX} dflash=${MUSE_DFLASH}) ..."
for i in $(seq 1 90); do curl -fsS "$BASE/health" >/dev/null 2>&1 && break; sleep 2; done
python3 bench/qwen-harness-loop/muse_sleep_loop.py
rc=$?
if [ -x "$BN" ]; then
  if [ $rc -eq 0 ]; then
    "$BN" emit --agent "$BRAIN_NET_AGENT" --kind reward --topic "$TOPIC" --text "loop pass" --ref "bench/qwen-harness-loop/muse_score.tsv" >/dev/null || true
  else
    "$BN" emit --agent "$BRAIN_NET_AGENT" --kind pain --topic "$TOPIC" --text "loop fail rc=$rc" --ref "bench/qwen-harness-loop/muse_lessons.md" >/dev/null || true
  fi
  "$BN" release --agent "$BRAIN_NET_AGENT" --topic "$TOPIC" --ref "bench/qwen-harness-loop/muse_score.tsv" >/dev/null || true
fi
exit $rc
