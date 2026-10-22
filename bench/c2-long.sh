#!/usr/bin/env bash
# usage: bench/c2-long.sh ENGINE PACK OUTDIR [PORT]
#
# C2-long (AMDHQ docs/design/latent-os/06-experiments.md): bench/checkpoint-api.sh
# with an 8k and a 32k P, f32 (BAROST01) then int8 (BAROST02) state file per
# length, extra pairs off. Each arm is its own gpu-wait job. Stops once the
# arms together hold the GPU past the prereg's 10-minute budget.
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$(realpath "$1"); pack=$2; out=$(realpath -m "$3"); port=${4:-8098}
mkdir -p "$out"
fails=()
for n in 8000 32000; do
  B4_TARGET_TOKENS=$n B4_PREP_ONLY=1 bench/b4-cross-host.sh "$eng" "$pack" "$out/prep-$n" > "$out/prep-$n.log" 2>&1 \
    || { echo "FAIL prep $n: $out/prep-$n.log"; exit 1; }
  for fmt in f32 int8; do
    arm=$fmt-$n; int8=0; [ "$fmt" = int8 ] && int8=1
    # The job times itself, so queue wait never counts against the budget.
    if gpu-wait run --priority 20 --vram 22 --timeout 300 -- env BARO_STATE_INT8=$int8 BARO_TMAX=32768 \
        BARO_CKPT_EXTRA_PAIRS= BARO_CKPT_P="$out/prep-$n/P.tokens" W="$out/$arm.gpu_s" \
        bash -c 's=$SECONDS; "$@"; rc=$?; echo $((SECONDS - s)) > "$W"; exit $rc' _ \
        bench/checkpoint-api.sh "$eng" "$pack" "$out/$arm" "$port" > "$out/$arm.log" 2>&1; then
      echo "PASS $arm ($(cat "$out/$arm.gpu_s") s)"
    else
      echo "FAIL $arm: $out/$arm.log"; fails+=("$arm")
    fi
    gpu_s=$(( ${gpu_s:-0} + $(cat "$out/$arm.gpu_s" 2>/dev/null || echo 300) ))
    [ "$gpu_s" -le 600 ] || { echo "FAIL budget: ${gpu_s}s GPU > 600s after $arm"; exit 1; }
  done
done
[ ${#fails[@]} -eq 0 ] || { echo "FAIL ${#fails[@]}/4 ${fails[*]}"; exit 1; }
