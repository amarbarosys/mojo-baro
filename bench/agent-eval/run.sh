#!/usr/bin/env bash
# Queue one eval job for one model under gpu-wait and wait for it.
#   run.sh MODEL.gguf [--runs 3] [--tasks E1,E2,...] [--out DIR] [--vram 20] [--mem 16] [--timeout 5400] [--port 18523]
# The job is bench/agent-eval/job.sh: it starts the lane binary .work/agent-target/release/baro-serve with BARO_AGENT_HOST=1 and
# BARO_AGENT_PROFILES, reads limits.tmax (>= 16384) from /health, runs every task N times, scores from the audit files, stops the
# server. gpu-wait drops the environment and stdin, so the secrets go through mode-600 files under .work/agent/eval-secrets
# (written here from this shell's CRAWL4AI_API_TOKEN or BARO_CRAWL4AI_TOKEN and CUA_MCP_TOKEN, removed on exit) and the URL goes in as
# `env CUA_MCP_URL=...` inside the queued command. Check `pack-fit PACK --tmax 16384 --used-gb <measured>` before a 9B or larger.
# Long: start it in the background and watch OUT/job.log. Exit: the job's status; 3 = no lane binary (the run is UNVERIFIED).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODEL=${1:?usage: run.sh MODEL.gguf [options]}
shift
RUNS=3; TASKS=""; OUT=""; VRAM=20; MEM=16; TIMEOUT=5400; PORT=18523
while [ $# -gt 0 ]; do
  case $1 in
    --runs) RUNS=$2; shift 2 ;;
    --tasks) TASKS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --vram) VRAM=$2; shift 2 ;;
    --mem) MEM=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    *) echo "FAIL args: unknown option $1"; exit 2 ;;
  esac
done
[ -f "$MODEL" ] || { echo "FAIL model: no such file $MODEL"; exit 1; }
BIN=$REPO/.work/agent-target/release/baro-serve
[ -x "$BIN" ] || { echo "FAIL start: no lane binary at $BIN (the serve-agent task builds it). The real run is UNVERIFIED."; exit 3; }
name=$(basename "${MODEL%.gguf}")
OUT=${OUT:-$REPO/.work/agent/eval/$name-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

SECRETS=$REPO/.work/agent/eval-secrets
mkdir -p "$SECRETS"; chmod 700 "$SECRETS"
trap 'rm -f "$SECRETS/crawl4ai-token" "$SECRETS/cua-token"' EXIT
tok=${BARO_CRAWL4AI_TOKEN:-${CRAWL4AI_API_TOKEN:-}}
if [ -n "$tok" ]; then (umask 077; printf '%s' "$tok" > "$SECRETS/crawl4ai-token"); else echo "note: no crawl4ai token in this shell, E1 to E4 will fail"; fi
if [ -n "${CUA_MCP_TOKEN:-}" ]; then (umask 077; printf '%s' "$CUA_MCP_TOKEN" > "$SECRETS/cua-token"); else echo "note: CUA_MCP_TOKEN not set, E7 and E8 will not be exercised"; fi

args=("$MODEL" "$OUT" --runs "$RUNS" --port "$PORT")
[ -z "$TASKS" ] || args+=(--tasks "$TASKS")
cmd="cd '$REPO' && env CUA_MCP_URL='${CUA_MCP_URL:-http://127.0.0.1:3000/mcp}' bench/agent-eval/job.sh"
for a in "${args[@]}"; do cmd+=" '$a'"; done
cmd+=" > '$OUT/job.log' 2>&1"
echo "queueing: gpu-wait run --timeout $TIMEOUT --vram $VRAM --mem $MEM (job log $OUT/job.log)"
rc=0
gpu-wait run --timeout "$TIMEOUT" --vram "$VRAM" --mem "$MEM" --cwd "$REPO" --label "agent-eval-$name" -- bash -c "$cmd" || rc=$?
echo "job exit $rc; status: $(cat "$OUT/job.status" 2>/dev/null || echo 'none written')"
[ ! -f "$OUT/report.md" ] || cat "$OUT/report.md"
exit "$rc"
