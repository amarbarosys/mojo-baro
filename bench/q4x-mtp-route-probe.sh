#!/usr/bin/env bash
set -euo pipefail
OUT=${1:?usage: q4x-mtp-route-probe.sh OUT BIN PROMPT [N_GEN]}; BIN=${2:?}; PROMPT=${3:?}; N_GEN=${4:-64}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
MTP=${MTP_PATH:-$HOME/Models/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}
K=${Q4X_SPEC:-2}; PMIN=${Q4X_SPEC_P:-0.5}; CACHE_GB=${Q4X_ECACHE_GB:-4}
fail() { echo "FAIL $1: $2"; exit 1; }
mkdir -p "$OUT"
[[ -x "$BIN" ]] || fail preflight "binary missing: $BIN"
[[ -f "$PROMPT" && -f "$GGUF" && -f "$MTP" ]] || fail preflight "prompt, GGUF, or MTP file missing"
TOKS=$(jq -er 'join(" ")' "$PROMPT") || fail preflight "prompt is not a token array"
read -r -a IDS <<< "$TOKS"
(( ${#IDS[@]} > 0 && N_GEN >= 16 )) || fail preflight "need tokens and at least 16 generated tokens"
TRACE="$OUT/routes.txt"
if ! gpu-wait run --vram 20 --timeout 900 -- env Q4X_MTP_TRACE="$TRACE" Q4X_MTP="$MTP" Q4X_SPEC="$K" Q4X_SPEC_P="$PMIN" Q4X_ECACHE_GB="$CACHE_GB" Q4X_TMAX=8192 Q4X_WARM=0 /usr/bin/time -f 'wall %e s rss %M KB' "$BIN" "$GGUF" "$N_GEN" "${IDS[@]}" > "$OUT/run.log" 2>&1; then
  fail gpu-run "see $OUT/run.log"
fi
rounds=$(awk '/^spec rounds/{print $3}' "$OUT/run.log")
[[ "$rounds" =~ ^[0-9]+$ ]] && (( rounds >= 4 )) || fail gpu-readback "need at least four MTP verify windows"
grep -q '^D ' "$TRACE" && grep -q '^V ' "$TRACE" || fail trace "draft or verify routes missing"
echo ROUTE_PROBE_PASS
