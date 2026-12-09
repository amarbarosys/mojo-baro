#!/usr/bin/env bash
set -euo pipefail
# QLoRA train + PEFT merge pipeline for Qwen4 (mined + SFT + toolcall data).
# Does NOT launch GPU jobs unless invoked without --dry-run.

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "usage: $0 [--dry-run] [--data PATH] [--out-dir DIR]"
  exit 0
fi

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

DATA="${DATA:-bench/qwen-harness-loop/sft_train.jsonl}"
OUT_DIR="${OUT_DIR:-.work/qlora-qwen4-adapter}"
MERGED_DIR="${MERGED_DIR:-.work/qlora-qwen4-merged}"

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN: GPU_STEP gpu-wait run --exclusive --mem 16 -- .venv/bin/mojo run bench/qwen-harness-loop/train_qlora.mojo --data $DATA --out-dir $OUT_DIR"
  echo "DRY_RUN: GPU_STEP gpu-wait run --exclusive --mem 16 -- .venv/bin/mojo run bench/qwen-harness-loop/merge_peft_adapter.mojo --adapter $OUT_DIR/adapter --out $MERGED_DIR"
  exit 0
fi

gpu-wait run --exclusive --mem 16 -- .venv/bin/mojo run bench/qwen-harness-loop/train_qlora.mojo --data "$DATA" --out-dir "$OUT_DIR"
gpu-wait run --exclusive --mem 16 -- .venv/bin/mojo run bench/qwen-harness-loop/merge_peft_adapter.mojo --adapter "$OUT_DIR/adapter" --out "$MERGED_DIR"
