#!/usr/bin/env bash
# Flash final-norm hidden rows for latent work (latent-wa beta + sanity checks, E8 retry): q4x batched prefill
# (Q4X_PREFILL=1, Q4X_HIDDEN_F32=1) over bench/q4x-prompts, keeps the LAST prompt position of each prompt
# (the row that predicts the first generated token) in OUT/last.f32 (N x 2560 f32) and that generated id in
# OUT/next_ids.txt, one per line, same order. All rows stay in OUT/<prompt>.bin.
# usage: bench/q4x-hidden-rows.sh OUT_DIR [N_PROMPTS]   (queues itself under gpu-wait; Q4X_BIN overrides the binary)
set -euo pipefail
OUT=${1:?out dir}; NP=${2:-20}
REPO=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
BIN=${Q4X_BIN:-.work/q4x-main/q4x}
D=2560
if [ -z "${Q4X_ROWS_INNER:-}" ]; then
  mkdir -p "$OUT"
  { echo "date $(date -Is)"; echo "commit $(git -C "$REPO" rev-parse HEAD)"; echo "binary $BIN sha256 $(sha256sum "$REPO/$BIN" | cut -c1-16)"
    echo "gguf $GGUF size $(stat -c %s "$GGUF")"; echo "env Q4X_PREFILL=1 Q4X_TMAX=256 Q4X_HIDDEN_F32=1"; } > "$OUT/receipt.txt"
  rc=0; gpu-wait run --vram 20 --timeout 1800 -- env Q4X_ROWS_INNER=1 Q4X_GGUF="$GGUF" Q4X_BIN="$BIN" HOME="$HOME" bash "$REPO/bench/q4x-hidden-rows.sh" "$OUT" "$NP" || rc=$?
  gpu-wait stats --days 1 | tail -3 >> "$OUT/receipt.txt"
  exit $rc
fi
cd "$REPO"
export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2
mkdir -p "$OUT"
echo "vram_free_gb $(for d in /sys/class/drm/card*/device; do [ -f $d/mem_info_vram_total ] && awk -v t=$(cat $d/mem_info_vram_total) -v u=$(cat $d/mem_info_vram_used) 'BEGIN { if (t > 20e9) printf "%.2f", (t - u) / 2^30 }'; done)" >> "$OUT/receipt.txt"
: > "$OUT/last.f32"; : > "$OUT/next_ids.txt"
fail=0; names=""
for p in $(ls bench/q4x-prompts/*.prompt | head -n "$NP"); do
  b=$(basename "$p" .prompt); T=$(jq length "$p"); ids=$(jq -r 'join(" ")' "$p")
  rm -f "$OUT/$b.bin" "$OUT/$b.bin.n"
  if ! env Q4X_HIDDEN="$OUT/$b.bin" Q4X_HIDDEN_F32=1 Q4X_PREFILL=1 Q4X_TMAX=256 "$BIN" "$GGUF" 1 $ids > "$OUT/$b.log" 2>&1 \
     || [ "$(cat "$OUT/$b.bin.n" 2>/dev/null)" != "$T" ] || ! grep -q '^ids ' "$OUT/$b.log"; then
    fail=$((fail + 1)); names="$names $b"; continue
  fi
  dd if="$OUT/$b.bin" bs=$((D * 4)) skip=$((T - 1)) count=1 status=none >> "$OUT/last.f32"
  grep '^ids ' "$OUT/$b.log" | awk '{print $NF}' >> "$OUT/next_ids.txt"
done
echo "rows $(( $(stat -c %s "$OUT/last.f32") / (D * 4) )) of $NP" >> "$OUT/receipt.txt"
if [ "$fail" -gt 0 ]; then echo "FAIL $fail/$NP$names (logs in $OUT)" | tee -a "$OUT/receipt.txt"; exit 1; fi
echo "PASS $NP/$NP rows in $OUT/last.f32" | tee -a "$OUT/receipt.txt"
