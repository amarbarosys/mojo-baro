#!/usr/bin/env bash
# Smoke loop-adapter training wrapper. Standard: mistake -> consolidation -> sleep -> verify
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VENV=.work/train-venv/bin/python
TOKENIZER=${TOKENIZER:-/home/mario/Models/Qwen4-35B-A3B-BARO/tokenizer.json}
OUT=${OUT:-.work/loop-adapter-smoke}
LESSONS=bench/qwen-harness-loop/lessons.md
consolidate(){ printf "\n## lesson %s %s\n- wrong: %s\n- fix: %s\n" "$1" "$(date '+%F %T')" "$2" "$3" >> "$LESSONS"; echo "sleep: consolidated $1"; }
verify(){ echo "verify: $1"; "$@"; }

mkdir -p "$OUT"
# 1) build dataset
verify $VENV bench/qwen-harness-loop/build_loop_dataset.py --tokenizer "$TOKENIZER" --out .work/loop-train --val 200 || {
  consolidate "build-loop-dataset" "dataset build failed" "inspect tokenizer/path/schema then retry"; exit 1; }
# 2) show trainer command (manual GPU window)
cat > "$OUT/cmd.txt" <<CMD
$VENV .work/loopedqwen-next/scripts/train_fp8_sft.py --help
# TODO: map args to local base/model/data/export loop_adapter_mlx.safetensors into $OUT
CMD
verify cat "$OUT/cmd.txt"
echo "READY: dataset built. Run trainer under gpu-wait after reviewing $OUT/cmd.txt"
