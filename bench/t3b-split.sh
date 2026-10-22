#!/usr/bin/env bash
# T3b stage 0 split (AMDHQ 06-experiments `## T3b`, amendment): where one engine's
# VRAM goes at BARO_TMAX=9216. Arm plain: device used from amdgpu sysfs, before and
# peak. Arm heaptide: same run under `heaptide run --gpu`, every hipMalloc with its
# call site (Mojo pools off). One 1-token request over stdin, engine exits on EOF.
set -euo pipefail
cd "$(dirname "$0")/.."

usage="usage: bench/t3b-split.sh ENGINE PACK OUTDIR"
eng=$(realpath "${1:?$usage}")
pack=$(realpath "${2:?$usage}")
out=$(realpath -m "${3:?$usage}")
tmax=${T3B_TMAX:-9216}
ht=${HEAPTIDE:-$HOME/iTools/bin/heaptide}
mkdir -p "$out"
fail() { echo "FAIL $1: $2"; exit 1; }
[ -x "$eng" ] || fail setup "no engine at $eng"
[ -x "$ht" ] || fail setup "no heaptide at $ht"

vram_used() {  # bytes used on the card with the most VRAM (amdgpu sysfs)
  for d in /sys/class/drm/card[0-9]/device; do
    echo "$(< "$d/mem_info_vram_total") $(< "$d/mem_info_vram_used")"
  done | sort -n | tail -1 | cut -d' ' -f2
}

echo "commit=$(git rev-parse --short HEAD) engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack BARO_TMAX=$tmax job=${GPU_WAITING_ROOM_JOB:-}" > "$out/arm.txt"
echo '{"id":1,"prompt":[27336,85895,506,220,16,15,15,11995],"n":1,"spec":false,"temperature":0}' > "$out/req.jsonl"
: > "$out/summary.txt"

run() {  # $1 arm, rest: optional wrapper command
  local arm=$1 base sampler
  shift
  base=$(vram_used)
  echo "$base" > "$out/$arm.peak"
  ( peak=$base; while :; do u=$(vram_used); if ((u > peak)); then peak=$u; echo "$peak" > "$out/$arm.peak"; fi; sleep 0.2; done ) &
  sampler=$!
  if ! "$@" env BARO_PACK="$pack" BARO_SERVE=1 BARO_SPEC=0 BARO_TMAX="$tmax" "$eng" \
      < "$out/req.jsonl" > "$out/$arm.out" 2> "$out/$arm.err"; then
    kill "$sampler"; fail "$arm" "$out/$arm.err"
  fi
  kill "$sampler"; wait "$sampler" 2> /dev/null || true
  grep -q '"id": *1' "$out/$arm.out" || fail "$arm" "no response for id 1 in $out/$arm.out"
  echo "$arm base=$base peak=$(< "$out/$arm.peak") delta=$(($(< "$out/$arm.peak") - base))" | tee -a "$out/summary.txt"
}

run plain
run heaptide "$ht" run --gpu --out "$out/heap" --
"$ht" report "$out/heap" --top 40 --fail-on leaks > "$out/heap-report.txt" || fail report "$out/heap-report.txt"
echo "PASS t3b-split: $out/summary.txt $out/heap-report.txt"
