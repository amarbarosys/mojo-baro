#!/usr/bin/env bash
# One arm of the expert-paging comparison (lane moe-paging, prereg docs/lanes/2026-11-21-moe-paging-prereg.md): one resident
# q4x process (Q4X_STDIN=1), every request a T=1 decode. The request list runs PASSES times in the same process:
# pass 1 starts on empty tiers (cold; SSD reads are O_DIRECT, so the page cache cannot warm them), pass 2 repeats the
# same requests (repeat-warm). The job runs under a RAM cap (cgroup MemoryMax through gpu-wait --mem) and the VRAM
# expert cache is fixed by ECACHE_GB; peak VRAM/GTT are sampled every second, peak RAM is the cgroup's memory.peak.
# usage: bench/q4x-page-ab.sh OUT LABEL "ENV" "PROMPT_GLOB" [NG=32] [PASSES=2]     queues itself under gpu-wait (<= 300 s)
#   ENV      arm-defining engine env, e.g. "Q4X_ZC=0" (unpaged, page cache) or "Q4X_PACK=.../experts.bin Q4X_RAM_GB=10"
#   env      ENGINE (.work/moe-paging/q4x-page)  ECACHE_GB (6)  MEM_GB (16)  VRAM_GB (ECACHE_GB + 7)  PRIO  GPU_DRY=1
# Output: OUT/LABEL.log (engine), OUT/LABEL.ids.pN (ids per pass), OUT/LABEL.txt (arm, read-back, per-pass summary).
# Ends "arm PASS" or "FAIL <step>: <reason>". Identity across arms: bench/q4x-page-ids.sh OUT.
set -euo pipefail
OUT=${1:?usage: q4x-page-ab.sh OUT LABEL ENV PROMPT_GLOB [NG] [PASSES]}; LABEL=${2:?label}; AENV=${3-}; GLOB=${4:?prompt glob}; NG=${5:-32}; PASSES=${6:-2}
REPO=$(cd "$(dirname "$0")/.." && pwd); . "$REPO/bench/min16k.sh"; min16k 16640 16000
ENGINE=$(realpath "${ENGINE:-$REPO/.work/moe-paging/q4x-page}"); ECACHE_GB=${ECACHE_GB:-6}; MEM_GB=${MEM_GB:-16}; VRAM_GB=${VRAM_GB:-$((ECACHE_GB + 7))}
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-BARO-d37ec15-00001-of-00003.gguf}
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$REPO"; mkdir -p "$OUT"; OUT=$(realpath "$OUT"); R="$OUT/$LABEL.txt"
if [ -z "${Q4X_PAGE_INNER:-}" ]; then
  for f in "$ENGINE" "$GGUF"; do [ -e "$f" ] || fail setup "missing $f"; done
  P=$(ls $GLOB) || fail setup "no prompts match $GLOB"
  : > "$OUT/$LABEL.req"; steps=0
  for ps in $(seq "$PASSES"); do for pf in $P; do
    echo "$(basename "$pf" .prompt).p$ps $NG $(jq -r 'join(" ")' "$pf")" >> "$OUT/$LABEL.req"; steps=$((steps + $(jq length "$pf") + NG - 1))
  done; done
  echo "cost: arm $LABEL, $(echo "$P" | wc -l) prompts x $PASSES passes, $steps T=1 steps, one job <= 300 s, vram $VRAM_GB GB shared, mem cap $MEM_GB GB"
  [ -z "${GPU_DRY:-}" ] || { echo "dry PASS: not queued"; exit 0; }
  exec gpu-wait run --label "q4x-page-$LABEL" ${PRIO:+--priority "$PRIO"} --shared --vram "$VRAM_GB" --mem "$MEM_GB" --timeout 300 -- env Q4X_PAGE_INNER=1 HOME="$HOME" PATH="$PATH" \
    ENGINE="$ENGINE" ECACHE_GB="$ECACHE_GB" MEM_GB="$MEM_GB" Q4X_GGUF="$GGUF" bash "$REPO/bench/q4x-page-ab.sh" "$OUT" "$LABEL" "$AENV" "$GLOB" "$NG" "$PASSES"
fi
card=""; for d in /sys/class/drm/card*/device; do [ -f "$d/mem_info_vram_total" ] && [ "$(cat "$d/mem_info_vram_total")" -gt 20000000000 ] && card=$d; done
[ -n "$card" ] || fail setup "no 24 GB card under /sys/class/drm"
v0=$(cat "$card/mem_info_vram_used"); free_mb=$(( ($(cat "$card/mem_info_vram_total") - v0) >> 20 ))
[ "$free_mb" -ge $(( (ECACHE_GB + 6) * 1024 + 2048 )) ] || fail fit "VRAM free $free_mb MB < cache $ECACHE_GB GB + 6 GB engine + 2048 MB margin"
cg=/sys/fs/cgroup$(awk -F: '$1 == 0 {print $3}' /proc/self/cgroup)
{ echo "arm $LABEL: $(date -Is) commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain -- serve kernels | wc -l) engine sha256 $(sha256sum "$ENGINE" | cut -c1-16)"
  echo "env: '$AENV' Q4X_ECACHE_GB=$ECACHE_GB Q4X_TMAX=16640 Q4X_WARM=0 NG=$NG passes=$PASSES mem_cap_gb=$MEM_GB cgroup_max=$(cat "$cg/memory.max" 2>/dev/null || echo ?)"
  echo "start: vram_used_mb $((v0 >> 20)) gtt_used_mb $(( $(cat "$card/mem_info_gtt_used") >> 20 )) mem_avail_mb $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) load $(cut -d' ' -f1 /proc/loadavg) caps $(gpu-wait gpu 2>/dev/null | grep -m1 '^caps' || echo none)"; } | tee "$R"
: > "$OUT/$LABEL.mem"
( while :; do echo "$(cat "$card/mem_info_vram_used") $(cat "$card/mem_info_gtt_used")" >> "$OUT/$LABEL.mem"; sleep 1; done ) & MPID=$!
trap 'kill $MPID 2>/dev/null || true' EXIT
rc=0
env $AENV Q4X_STDIN=1 Q4X_TMAX=16640 Q4X_WARM=0 Q4X_ECACHE_GB="$ECACHE_GB" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 \
  /usr/bin/time -f 'engine wall %e s maxrss_mb %M' "$ENGINE" "$GGUF" < "$OUT/$LABEL.req" > "$OUT/$LABEL.log" 2>&1 || rc=$?
kill $MPID 2>/dev/null || true
[ "$rc" = 0 ] || fail engine "rc $rc: $(grep -m1 -iE 'error|fault|Unhandled' "$OUT/$LABEL.log" | cut -c1-200)"
nreq=$(wc -l < "$OUT/$LABEL.req"); [ "$(grep -c '^out ' "$OUT/$LABEL.log")" = "$nreq" ] || fail answers "$(grep -c '^out ' "$OUT/$LABEL.log") of $nreq answers"
{ echo "read-back: $(grep -m1 '^q4x: expert source' "$OUT/$LABEL.log" | cut -c1-120) | $(grep -m1 '^q4x: expert cache' "$OUT/$LABEL.log" | cut -c1-90) | $({ grep -m1 '^q4x: paged' "$OUT/$LABEL.log" || echo 'unpaged'; } | cut -c1-150) | $({ grep -m1 '^q4x: preload' "$OUT/$LABEL.log" || echo 'no preload'; } | cut -c1-110)"
  echo "peak: vram_engine_mb $(( ($(sort -n "$OUT/$LABEL.mem" | tail -1 | cut -d' ' -f1) - v0) >> 20 )) gtt_mb $(( $(cut -d' ' -f2 "$OUT/$LABEL.mem" | sort -n | tail -1) >> 20 )) ram_cgroup_peak_mb $(( $(cat "$cg/memory.peak" 2>/dev/null || echo 0) >> 20 )) $(grep -m1 '^engine wall' "$OUT/$LABEL.log" | awk '{print "maxrss_mb", int($6 / 1024), "wall_s", $3}')"; } | tee -a "$R"
per=$((nreq / PASSES))
for ps in $(seq "$PASSES"); do
  grep '^out ' "$OUT/$LABEL.log" | sed -n "$(( (ps - 1) * per + 1 )),$(( ps * per ))p" | sed 's/\.p[0-9]* / /' > "$OUT/$LABEL.ids.p$ps"
  grep '^gen ms/token' "$OUT/$LABEL.log" | sed -n "$(( (ps - 1) * per + 1 )),$(( ps * per ))p" | awk '{print $3}' | sort -n > "$OUT/$LABEL.ms.p$ps"
  med=$(awk '{a[NR] = $1} END {print (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2}' "$OUT/$LABEL.ms.p$ps")
  pg=$({ grep '^paging' "$OUT/$LABEL.log" || true; } | sed -n "$(( (ps - 1) * per + 1 )),$(( ps * per ))p" | awk '{t += $3; v += $5 * $3; r += $7 * $3; s += $11 * $3; h += $13 * $3; d += $15 * $3; w += $17 * $3} END {if (t > 0) printf "vram_hit_pct %.1f ram_hit_pct %.1f ssd_mb_per_token %.1f h2d_mb_per_token %.1f d2h_mb_per_token %.1f disk_wait_ms_per_token %.2f", v / t, r / t, s / t, h / t, d / t, w / t; else printf "unpaged"}')
  mb=$(grep '^expert misses' "$OUT/$LABEL.log" | sed -n "$(( (ps - 1) * per + 1 )),$(( ps * per ))p" | awk '{s += $8; n++} END {printf "%.1f", s / n}')
  ple=$(grep '^prof ple host' "$OUT/$LABEL.log" | sed -n "$(( (ps - 1) * per + 1 )),$(( ps * per ))p" | awk '{s += $5; n++} END {printf "%.2f", s / n}')
  echo "pass $ps ($([ "$ps" = 1 ] && echo cold || echo repeat-warm)): prompts $per gen_ms_per_token median $med min $(head -1 "$OUT/$LABEL.ms.p$ps") max $(tail -1 "$OUT/$LABEL.ms.p$ps") tok_s $(awk -v m="$med" 'BEGIN {printf "%.2f", 1000 / m}') first_request_ms $(grep '^gen ms/token' "$OUT/$LABEL.log" | sed -n "$(( (ps - 1) * per + 1 ))p" | awk '{printf "%.1f", $3}') miss_mb_per_token $mb ple_host_ms $ple | $pg" | tee -a "$R"
done
echo "arm PASS: $R"
