#!/usr/bin/env bash
# neuron.sh OUT STEPS LR [ARMS="real shuffled none"] [SEEDS="110 111 112"] [extra k=v ...]: all runs in parallel inside one gpu-wait job.
# Run as: gpu-wait run --timeout 600 -- miniagi/latent/neuron.sh ... ; needs .work/neuron/neuron and DATA (default .work/neuron/sub).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=$1; STEPS=$2; LR=$3; ARMS=${4:-"real shuffled none"}; SEEDS=${5:-"110 111 112"}; shift 5 || shift $#
DATA=${DATA:-$PWD/.work/neuron/sub}
BIN=${BIN:-.work/neuron/neuron}
[ -x "$BIN" ] && [ -f "$DATA/ent.f32" ] || { echo "FAIL prep: $BIN or $DATA missing"; exit 1; }
mkdir -p "$OUT"
pids=()
for a in $ARMS; do for s in $SEEDS; do
  "$BIN" "$a" "$STEPS" 256 "$s" data="$DATA" lr="$LR" "$@" > "$OUT/$a-$s.log" 2>&1 &
  pids+=($!)
done; done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -h "^RESULT" "$OUT"/*.log | sort > "$OUT/results.txt"
cat "$OUT/results.txt"
[ "$rc" = 0 ] && [ "$(wc -l < "$OUT/results.txt")" = "${#pids[@]}" ] || { echo "FAIL run: $(grep -L '^RESULT' "$OUT"/*.log | tr '\n' ' ')"; exit 1; }
