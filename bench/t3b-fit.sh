#!/usr/bin/env bash
# T3b stage 0 (AMDHQ 06-experiments `## T3b`): two baro-serve engines resident
# together at BARO_TMAX=9216, each answers one 1-token request; device VRAM
# sampled from amdgpu sysfs the whole time. Gate: both answer, peak used < 23.0e9 B.
# A HIP IPC handle needs its owner alive, so T3b needs this overlap to fit.
set -euo pipefail
cd "$(dirname "$0")/.."

eng=$(realpath "${1:?usage: bench/t3b-fit.sh ENGINE PACK OUTDIR [PORT]}")
pack=$(realpath "${2:?usage: bench/t3b-fit.sh ENGINE PACK OUTDIR [PORT]}")
out=$(realpath -m "${3:?usage: bench/t3b-fit.sh ENGINE PACK OUTDIR [PORT]}")
port=${4:-8250}
tmax=${T3B_TMAX:-9216}
bar=23000000000
serve=serve/target/release/baro-serve
mkdir -p "$out"
fail() { echo "FAIL $1: $2"; exit 1; }
[ -x "$eng" ] || fail setup "no engine at $eng"
[ -x "$serve" ] || fail setup "no $serve"

echo "commit=$(git rev-parse --short HEAD) dirty='$(git status --porcelain | head -c 80)' engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) serve sha=$(sha256sum "$serve" | cut -c1-16) pack=$pack BARO_TMAX=$tmax bar=$bar job=${GPU_WAITING_ROOM_JOB:-}" > "$out/arm.txt"

vram_used() {  # bytes used on the card with the most VRAM (amdgpu sysfs)
  for d in /sys/class/drm/card[0-9]/device; do
    echo "$(< "$d/mem_info_vram_total") $(< "$d/mem_info_vram_used")"
  done | sort -n | tail -1 | cut -d' ' -f2
}

pids=()
stop_all() {
  for p in "${pids[@]}"; do kill -- -"$p" 2> /dev/null || kill "$p" 2> /dev/null || true; done
  wait 2> /dev/null || true
}
trap stop_all EXIT

base=$(vram_used)
echo "phase=base used=$base" | tee "$out/samples.txt"
( while :; do echo "t=$(date +%s.%N) used=$(vram_used)" >> "$out/samples.txt"; sleep 0.5; done ) &
pids+=($!)

start() {  # $1 name, $2 port
  mkdir -p "$out/ckpts-$1"
  setsid env BARO_PACK="$pack" BARO_CKPT_DIR="$out/ckpts-$1" BARO_SPEC=0 BARO_TMAX="$tmax" \
    "$serve" --engine "$eng" --pack "$pack" --port "$2" > "$out/serve-$1.out" 2> "$out/serve-$1.err" &
  pids+=($!)
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$2/health" > /dev/null 2>&1 && break; sleep 1; done
  curl -sf "http://127.0.0.1:$2/health" > /dev/null || fail "health $1" "$out/serve-$1.err"
}
ask() {  # $1 name, $2 port: one 1-token completion over token ids, must return a choice
  curl -sf -X POST "http://127.0.0.1:$2/v1/completions" -H 'content-type: application/json' \
    -d '{"prompt":[27336,85895,506,220,16,15,15,11995],"max_tokens":1}' > "$out/answer-$1.json" \
    || fail "answer $1" "$out/serve-$1.err"
  python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))["choices"]; assert c, "no choices"; print(json.dumps(c[0])[:120])' \
    "$out/answer-$1.json" || fail "answer $1" "$out/answer-$1.json"
}

start a "$port"; ask a "$port"
a_used=$(vram_used); echo "phase=a_resident used=$a_used" | tee -a "$out/samples.txt"
start b $((port + 1)); ask b $((port + 1)); ask a "$port"
ab_used=$(vram_used); echo "phase=ab_resident used=$ab_used" | tee -a "$out/samples.txt"

peak=$(grep -oE 'used=[0-9]+' "$out/samples.txt" | cut -d= -f2 | sort -n | tail -1)
python3 - "$base" "$a_used" "$ab_used" "$peak" "$bar" > "$out/verdict.txt" <<'PY'
import sys
base, a, ab, peak, bar = map(int, sys.argv[1:])
g = lambda b: f"{b/1e9:.2f} GB ({b/2**30:.2f} GiB)"
print(f"base {g(base)}")
print(f"engine A alone {g(a - base)}")
print(f"engine B added {g(ab - a)}")
print(f"peak device used {g(peak)}, bar < {g(bar)}")
print("PASS t3b-fit" if peak < bar else "FAIL t3b-fit: peak over bar")
PY
cat "$out/verdict.txt"
tail -1 "$out/verdict.txt" | grep -q '^PASS'
