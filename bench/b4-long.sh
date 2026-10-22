#!/usr/bin/env bash
# usage: bench/b4-long.sh ENGINE PACK OUTDIR [PORT]
#
# B4-long (AMDHQ docs/design/latent-os/06-experiments.md): bench/b4-cross-host.sh
# at P = 8,000 and 32,000 ids, f32 then int8 state file, with the prereg's
# direction calls. Needs sudo (netns, veth, tc, firewall-cmd) and the GPU through
# gpu-wait. Stops once the arms pass the amended prereg's 15-minute budget (wall clock per
# arm, so start it on an empty queue: gpu-wait list).
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$(realpath "$1"); pack=$2; out=$(realpath -m "$3"); port=${4:-8099}
mkdir -p "$out"
sudo -n true 2>/dev/null || sudo -v  # -v alone asks for a password even under NOPASSWD rules
fails=(); spent=0
for arm in f32-8000 int8-8000 f32-32000 int8-32000; do
  fmt=${arm%-*}; n=${arm#*-}; int8=0; [ "$fmt" = int8 ] && int8=1
  pred="100mbit=recipe,1gbit=none,10gbit=payload"
  [ "$arm" = int8-32000 ] && pred="100mbit=recipe,1gbit=payload,10gbit=payload"
  s=$SECONDS
  if B4_TARGET_TOKENS=$n BARO_TMAX=32768 BARO_STATE_INT8=$int8 B4_PREDICT=$pred \
      bench/b4-cross-host.sh "$eng" "$pack" "$out/$arm" "$port" > "$out/$arm.log" 2>&1; then
    echo "PASS $arm ($((SECONDS - s)) s)"
  else
    echo "FAIL $arm: $out/$arm.log, $(grep -m1 'VERDICT' "$out/$arm/receipt.md" 2>/dev/null || echo 'no receipt')"; fails+=("$arm")
  fi
  spent=$((spent + SECONDS - s))
  [ "$spent" -le 900 ] || { echo "FAIL budget: ${spent}s > 900s after $arm"; exit 1; }
done
[ ${#fails[@]} -eq 0 ] || { echo "FAIL ${#fails[@]}/4 ${fails[*]}"; exit 1; }
