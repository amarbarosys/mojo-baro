#!/usr/bin/env bash
# usage: bench/draft-accept.sh SRC_ENGINE SRC_PACK TARGET_LOGS_DIR OUTDIR
# How often would a second (source) model's greedy token equal the target's next token? Teacher-forces the
# source engine on the target's own generated ids (GENERATED lines of TARGET_LOGS_DIR/<prompt>_c1.log) and reads
# its "forced agreement a / b". Any source engine and pack that share the target's tokenizer work; the
# tokenizer hash is the caller's check. Position-wise k=1 acceptance, an upper bound for a chained draft.
set -euo pipefail
cd "$(dirname "$0")/.."
eng=$1 pack=$2 logs=$3 out=$4
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 12 --timeout 900 --label draft-accept -- "$0" "$@"
fi
mkdir -p "$out"; tot_a=0; tot_b=0
for P in bench/mtp-prompts/*.tokens; do
  n=$(basename "$P" .tokens)
  grep '^GENERATED' "$logs/${n}_c1.log" | sed 's/^GENERATED: *//' > "$out/$n.force"
  env BARO_PACK=$pack BARO_PROMPT=$P BARO_FORCE="$out/$n.force" BARO_SPEC=0 BARO_MEGA=0 "$eng" > "$out/$n.log" 2>&1
  l=$(grep 'forced agreement:' "$out/$n.log" | tail -1) || { echo "FAIL $n: no agreement line"; exit 1; }
  a=$(sed 's/.*agreement: *\([0-9]*\) \/ *\([0-9]*\).*/\1/' <<< "$l"); b=$(sed 's/.*agreement: *\([0-9]*\) \/ *\([0-9]*\).*/\2/' <<< "$l")
  echo "$n $a / $b"; tot_a=$((tot_a + a)); tot_b=$((tot_b + b))
done
echo "TOTAL $tot_a / $tot_b = $(python3 -c "print(round(100*$tot_a/$tot_b,1))")%"
