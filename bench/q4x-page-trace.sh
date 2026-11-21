#!/usr/bin/env bash
# Records the routed expert ids of q4x decode (Q4X_EXPERTS) for the paging replay (tools/moe-pagesim.mojo).
# Routing is exact and does not depend on the cache, so the tiers here (paged: Q4X_PACK, a small RAM tier, no pinned
# mmap) change speed only. The unpaged page-cache arm timed out at 300 s under a 12 GB RAM cap (2026-11-21). One resident process, every token a T=1 step (prompt tokens too): 48 lines a token.
# usage: bench/q4x-page-trace.sh OUT "PROMPT_GLOB" [NG=128]     runs itself under gpu-wait (<= 300 s, RAM capped)
#   env ENGINE (default .work/moe-paging/q4x-page)  PACK (experts.bin)  ECACHE_GB (8)  VRAM_GB (15)  MEM_GB (12)  PRIO (gpu-wait priority)
#       GPU_DRY=1 stops before the engine
# Output: OUT/trace.experts ("il id0 .. id9"), OUT/requests.txt ("TAG NG ids"), OUT/tokens.txt ("TAG prompt_ids steps"),
#   OUT/mem.txt (vram_used gtt_used per second), OUT/arm.txt. Ends "trace PASS" or "FAIL <step>: <reason>".
set -euo pipefail
OUT=${1:?usage: q4x-page-trace.sh OUT PROMPT_GLOB [NG]}; GLOB=${2:?prompt glob}; NG=${3:-128}
REPO=$(cd "$(dirname "$0")/.." && pwd); . "$REPO/bench/min16k.sh"; min16k 16640 16000
ENGINE=$(realpath "${ENGINE:-$REPO/.work/moe-paging/q4x-page}"); ECACHE_GB=${ECACHE_GB:-8}; VRAM_GB=${VRAM_GB:-15}; MEM_GB=${MEM_GB:-12}
PACK=${PACK:-$HOME/Models/qwen3.8-flash-next/paged/experts.bin}
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-BARO-d37ec15-00001-of-00003.gguf}
fail() { echo "FAIL $1: $2"; exit 1; }
if [ -z "${Q4X_TRACE_INNER:-}" ]; then
  mkdir -p "$OUT"; OUT=$(realpath "$OUT")
  for f in "$ENGINE" "$GGUF" "$PACK"; do [ -e "$f" ] || fail setup "missing $f"; done
  cd "$REPO"; P=$(ls $GLOB) || fail setup "no prompts match $GLOB"
  : > "$OUT/requests.txt"; : > "$OUT/tokens.txt"; tot=0
  for pf in $P; do
    n=$(jq length "$pf"); b=$(basename "$pf" .prompt)
    echo "$b $NG $(jq -r 'join(" ")' "$pf")" >> "$OUT/requests.txt"
    echo "$b $n $((n + NG - 1))" >> "$OUT/tokens.txt"; tot=$((tot + n + NG - 1))
  done
  echo "cost: 1 arm x $(wc -l < "$OUT/requests.txt") prompts, $tot T=1 steps, timeout 300 s, vram $VRAM_GB GB shared, mem cap $MEM_GB GB"
  [ -z "${GPU_DRY:-}" ] || { echo "dry PASS: requests built, engine not started"; exit 0; }
  exec gpu-wait run --label q4x-page-trace ${PRIO:+--priority "$PRIO"} --shared --vram "$VRAM_GB" --mem "$MEM_GB" --timeout 300 -- env Q4X_TRACE_INNER=1 HOME="$HOME" PATH="$PATH" \
    ENGINE="$ENGINE" PACK="$PACK" ECACHE_GB="$ECACHE_GB" Q4X_GGUF="$GGUF" bash "$REPO/bench/q4x-page-trace.sh" "$OUT" "$GLOB" "$NG"
fi
cd "$REPO"
card=""; for d in /sys/class/drm/card*/device; do [ -f "$d/mem_info_vram_total" ] && [ "$(cat "$d/mem_info_vram_total")" -gt 20000000000 ] && card=$d; done
[ -n "$card" ] || fail setup "no 24 GB card under /sys/class/drm"
free_mb=$(( ($(cat "$card/mem_info_vram_total") - $(cat "$card/mem_info_vram_used")) >> 20 ))
[ "$free_mb" -ge $(( (ECACHE_GB + 6) * 1024 + 2048 )) ] || fail fit "VRAM free $free_mb MB < cache $ECACHE_GB GB + 6 GB engine + 2048 MB margin"
{ echo "date $(date -Is) commit $(git rev-parse --short HEAD) engine=$ENGINE sha256 $(sha256sum "$ENGINE" | cut -c1-16)"
  echo "knobs: Q4X_STDIN=1 Q4X_TMAX=16640 Q4X_PACK=$PACK Q4X_RAM_GB=4 Q4X_WARM=0 Q4X_ECACHE_GB=$ECACHE_GB NG=$NG prompts=$(wc -l < "$OUT/requests.txt")"
  echo "start vram_free_mb $free_mb gtt_used $(cat "$card/mem_info_gtt_used") mem_avail_kb $(awk '/MemAvailable/ {print $2}' /proc/meminfo)"; } | tee "$OUT/arm.txt"
: > "$OUT/mem.txt"; : > "$OUT/trace.experts"
( while :; do echo "$(cat "$card/mem_info_vram_used") $(cat "$card/mem_info_gtt_used")" >> "$OUT/mem.txt"; sleep 1; done ) & MPID=$!
trap 'kill $MPID 2>/dev/null || true' EXIT
rc=0
env Q4X_STDIN=1 Q4X_TMAX=16640 Q4X_PACK="$PACK" Q4X_RAM_GB=4 Q4X_WARM=0 Q4X_ECACHE_GB="$ECACHE_GB" Q4X_EXPERTS="$OUT/trace.experts" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 \
  "$ENGINE" "$GGUF" < "$OUT/requests.txt" > "$OUT/engine.log" 2>&1 || rc=$?
kill $MPID 2>/dev/null || true
[ "$rc" = 0 ] || fail engine "rc $rc: $(grep -m1 -iE 'error|fault|raise' "$OUT/engine.log" | cut -c1-200)"
want=$(awk '{s += $3} END {print s * 48}' "$OUT/tokens.txt"); got=$(wc -l < "$OUT/trace.experts")
[ "$got" = "$want" ] || fail count "trace has $got lines, expected $want (steps x 48)"
[ "$(grep -c '^out ' "$OUT/engine.log")" = "$(wc -l < "$OUT/requests.txt")" ] || fail answers "$(grep -c '^out ' "$OUT/engine.log") answers"
echo "peak vram_gb $(sort -n "$OUT/mem.txt" | tail -1 | awk '{printf "%.2f", $1 / 2^30}') peak gtt_gb $(awk '{print $2}' "$OUT/mem.txt" | sort -n | tail -1 | awk '{printf "%.2f", $1 / 2^30}')" | tee -a "$OUT/arm.txt"
grep -E '^(gen ms/token|expert misses)' "$OUT/engine.log" | tail -2 | tee -a "$OUT/arm.txt"
echo "trace PASS: $got lines, $((got / 48)) steps -> $OUT/trace.experts"
