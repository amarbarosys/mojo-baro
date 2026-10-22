#!/usr/bin/env bash
# usage: bench/replay-window-trace.sh ENGINE PACK STATE_FILE P_TOKENS SUFFIX_TOKENS OUTDIR
#
# R3 step 4 (AMDHQ 06): one rocprofv3 kernel trace of the engine in prompt-file
# mode: BARO_STATE_LOAD=STATE_FILE (an 8k checkpoint), prompt = P + suffix, one
# generated token, BARO_REPLAY_M=${REPLAY_M:-4}. The run is the state load,
# the replay windows over the suffix rows, and one decode step; OUTDIR/kernels.md
# is rocprof-kernels' per-variant table (device us, calls, grid). Self-queues.
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$(realpath "$1"); pack=$(realpath "$2"); st=$(realpath "$3"); ptok=$(realpath "$4"); stok=$(realpath "$5"); out=$(realpath -m "$6")
fail() { echo "FAIL $1: $2"; exit 1; }
[ -x "$eng" ] || fail setup "no engine at $eng"; [ -f "$st" ] || fail setup "no state file $st"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  mkdir -p "$out"
  exec gpu-wait run --priority "${TRACE_PRIORITY:-20}" --vram 22 --timeout 300 -- env REPLAY_M="${REPLAY_M:-4}" "$0" "$@"
fi
export LC_ALL=C
cat "$ptok" "$stok" | tr -s ' \n' '\n' | grep -v '^$' | tr '\n' ' ' > "$out/prompt-tokens.txt"
n=$(wc -w < "$out/prompt-tokens.txt")
echo "commit=$(git rev-parse --short HEAD) dirty='$(git status --porcelain | head -c 80)' engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack state=$st prompt_tokens=$n replay_m=${REPLAY_M:-4} job=${GPU_WAITING_ROOM_JOB:-}" > "$out/arm.txt"
rm -rf "$out/tr"; mkdir -p "$out/tr"
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d "$out/tr" -o tr -- \
  env BARO_SERVE=0 BARO_PACK="$pack" BARO_PROMPT="$out/prompt-tokens.txt" BARO_STATE_LOAD="$st" BARO_TMAX=32768 BARO_SPEC=0 BARO_REPLAY_M="${REPLAY_M:-4}" BARO_CKPT=8 \
  "$eng" > "$out/engine.log" 2>&1 || fail engine "$out/engine.log"
csv=$(find "$out/tr" -name '*kernel_trace.csv' | head -1); [ -n "$csv" ] || fail trace "no kernel_trace.csv under $out/tr"
cp "$csv" "$out/kernel_trace.csv"
grep -E 'state loaded|BARO_REPLAY_M|TMAX:|prefill rows|GENERATED' "$out/engine.log" | head -8 | tee -a "$out/arm.txt"
~/iTools/bin/rocprof-kernels "$out/kernel_trace.csv" 2>&1 | grep -v Crashpad | tee "$out/kernels.md"
echo "written $out/kernels.md"
