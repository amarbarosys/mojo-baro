#!/usr/bin/env bash
# usage: bench/kv-int8-agree.sh OUTDIR   (re-execs under gpu-wait; about 8 minutes; reuses bench/force-ab-serve.sh)
# Does the int8 KV cache (engine-kv8-fix2, 33,280 B/token) keep the 27B's greedy tokens? Teacher-forced agreement on the 20 mtp-prompts,
# 64 ids each, reference = f32 KV engine-lean. Control = f32 against another f32 build (engine-s5): the floor for a model that varies
# run to run on some prompts (p03 p06 p08 p09 p12 p15 p17).
# Preregistered (committed before the run), bars from the C19/C20 precedent: int8 mean >= 98 and min >= 90; control mean >= 99.
# A miss limits the claim: the 131k window then holds for loading, not for quality.
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh; min16k 16384 16000
out=$(realpath -m "${1:?usage: bench/kv-int8-agree.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 19 --timeout 1500 -- env GPU_WAITING_ROOM_JOB=1 PATH="$PATH" "$PWD/bench/kv-int8-agree.sh" "$out"
fi
fail() { echo "FAIL $1: $2"; exit 1; }
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
ref=$PWD/.work/bake27/engine-lean; ctl=$PWD/.work/bake27/engine-s5; kv8=$PWD/.work/crew/engine-kv8-fix2
for e in "$ref" "$ctl" "$kv8"; do [ -x "$e" ] || fail setup "$e"; done
E="BARO_PACK=$PWD/.work/bake27/verify3/pack BARO_MEGA=1 BARO_EMBD_HOST=1 BARO_TMAX=16384"
echo "ref=$(sha256sum "$ref" | cut -c1-16) ctl=$(sha256sum "$ctl" | cut -c1-16) int8=$(sha256sum "$kv8" | cut -c1-16) env='$E'" > "$out/arm.txt"
bench/force-ab-serve.sh "$ref" "$ctl" "$out/control" "$E" > "$out/control.log" 2>&1 || true
bench/force-ab-serve.sh "$ref" "$kv8" "$out/int8" "$E" > "$out/int8.log" 2>&1 || true
for k in control int8; do echo "$k: $(grep -E '^prompts ' "$out/$k.log" | tail -1) $(grep -E '^FAIL' "$out/$k.log" | tail -1)" | tee -a "$out/arm.txt"; done
python3 - "$out" <<'PY' | tee -a "$out/arm.txt"
import re, sys
out = sys.argv[1]
def stats(k):
    m = re.search(r"min ([0-9.]+)%\s+mean ([0-9.]+)%", open(f"{out}/{k}.log").read())
    return (float(m.group(1)), float(m.group(2))) if m else None
c, i = stats("control"), stats("int8")
print(f"control min/mean {c}  int8 min/mean {i}")
if not c or not i: print("VERDICT: VOID (an arm printed no stats)"); sys.exit(1)
ok = i[1] >= 98 and i[0] >= 90 and c[1] >= 99
print("VERDICT:", "PASS (int8 KV keeps the greedy tokens within the bars)" if ok else "MISS (int8 KV quality limits the 131k claim; see per-prompt tables)")
PY
