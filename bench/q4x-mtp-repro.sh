#!/usr/bin/env bash
# Regression for the mtp_pass ehoff[n-1] out-of-bounds (2026-10-21): 3 short prompts, MTP window K in {1,2,4}, Q4X_SPEC_P=0 so every window is full, 16K window.
# usage: bench/q4x-mtp-repro.sh BIN OUT      PASS = no run aborts and every run prints its spec line; FAIL names the first crash.
set -euo pipefail
BIN=${1:?usage: q4x-mtp-repro.sh BIN OUT}; OUT=${2:?}; mkdir -p "$OUT"
REPO=$(cd "$(dirname "$0")/.." && pwd); . "$REPO/bench/min16k.sh"; min16k 16384 16000
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
MTP=${MTP_PATH:-$HOME/Models/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}
if [ -z "${REPRO_INNER:-}" ]; then
  exec gpu-wait run --vram 20 --timeout 1800 -- env REPRO_INNER=1 HOME="$HOME" PATH="$PATH" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 bash "$REPO/bench/q4x-mtp-repro.sh" "$BIN" "$OUT"
fi
cd "$REPO"; fails=0
echo "bin=$BIN sha256 $(sha256sum "$BIN" | cut -c1-16) mtp=$MTP" | tee "$OUT/receipt.txt"
for k in 1 2 4; do for p in $(ls bench/q4x-prompts/*.prompt | head -3); do
  l=$OUT/k$k-$(basename "$p" .prompt).log
  if env Q4X_TMAX=16384 Q4X_MTP="$MTP" Q4X_SPEC=$k Q4X_SPEC_P=0 "$BIN" "$GGUF" 32 $(jq -r 'join(" ")' "$p") >"$l" 2>&1 && grep -q '^spec rounds' "$l"; then r=ok
  else r="CRASH: $(grep -m1 -iE 'index|out of bounds|exception|error' "$l" | cut -c1-100)"; fails=$((fails + 1)); fi
  echo "K=$k $(basename "$p" .prompt) $r $(grep -o 'tokens/round [0-9.]*' "$l")" | tee -a "$OUT/receipt.txt"
done; done
[ "$fails" -eq 0 ] || { echo "FAIL repro: $fails of 9 runs crashed (receipt $OUT/receipt.txt)"; exit 1; }
echo "PASS repro: 9 of 9 runs complete"
