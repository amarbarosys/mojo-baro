#!/usr/bin/env bash
# The same check on a larger spark bake (Qwen3-8B Q4_K_M: 36 layers, hd 128, NEOX rope, QK norm, 4096 hidden) with the lane
# and base engines built on its profile (bench/feat/spark/build.sh lane-q3 PROFILE; base from 652dcfd). Not run: llama.cpp arms
# (8B on CPU), the 32768 eviction reference (KV does not fit); those lines say UNVERIFIED.
# Usage inside gpu-wait (VRAM about 14 GB): bench/feat/spark/check-big.sh OUTDIR
set -uo pipefail
cd "$(dirname "$0")/../../.."
O=.work/feat/spark/out
exec env BASE=$O/base-q3 LANE=$O/lane-q3 REF32K=$O/lane-q3 PACK=$PWD/.work/feat/spark/q3/pack \
  GGUF=$HOME/Models/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf NPROMPTS=${NPROMPTS:-8} NO_LLAMA=1 NO_REF32K=1 \
  LORA_DIM="--h 4096 --qdim 4096 --kvdim 1024 --ffn 12288 --layers 36" STEPS="${STEPS:-inert yarn lora evict refuse shape}" \
  bash bench/feat/spark/check.sh "$@"
