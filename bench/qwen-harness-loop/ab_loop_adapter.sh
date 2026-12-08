#!/usr/bin/env bash
# A/B gate for a new loop_adapter_mlx.safetensors directory: 256/256 parity + eval_mined.py.
# Standard: mistake -> consolidation -> sleep -> verify
set -euo pipefail
LESSONS=bench/qwen-harness-loop/lessons.md
SINDEX=~/Brain/SINDEX/mojo-baro.md
consolidate(){ printf "\n## lesson %s %s\n- wrong: %s\n- fix: %s\n" "$1" "$(date '+%F %T')" "$2" "$3" >> "$LESSONS"; echo "sleep: consolidated $1"; }
verify(){ echo "verify: $1"; }
LOOP_DIR=${1:?usage: ab_loop_adapter.sh NEW_LOOP_DIR}
MODEL=${2:-/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf}
ENGINE=${ENGINE:-.work/q4x-dev}

[ -f "$LOOP_DIR/loop_adapter_mlx.safetensors" ] || { consolidate "ab-missing-adapter" "missing $LOOP_DIR/loop_adapter_mlx.safetensors" "provide loop_adapter_mlx.safetensors"; echo "FAIL: missing $LOOP_DIR/loop_adapter_mlx.safetensors"; exit 1; }

echo "=== 1. Parity Gate (256/256) ==="
Q4X_TMAX=16384 Q4X_LOOP_DIR="$LOOP_DIR" bash bench/q4x-35b-check.sh "$ENGINE" "$MODEL"

echo "=== 2. Quality Eval (eval_mined.py) ==="
python3 bench/qwen-harness-loop/eval_mined.py
