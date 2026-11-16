#!/usr/bin/env bash
# CPU prep for model A: engine build with Qwen3.8-27B shape flags, kq pack, q4 pack. No GPU.
# usage: .work/nerkyor/prep.sh   (run from the worktree root, under systemd-run --user --scope -p MemoryMax=24G)
set -euo pipefail
cd "$(dirname "$0")/../.."
A=$HOME/Models/qwen38-27b-nerkyor-coder-q4lynn/Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP.gguf
O=.work/nerkyor
FLAGS="-D BARO_MODEL=qwen35 -D BARO_H=5120 -D BARO_N_LAYERS=64 -D BARO_NQH=24 -D BARO_FFN=17408 -D BARO_SSM_NH_V=48 -D BARO_YARN=0 -D BARO_SEQ_CAP=1 -D BARO_SLOTS=4 -D BARO_DOT_UNROLL=2 -D BARO_TURBO=1"
[ -f "$A" ] || { echo "FAIL setup: no $A"; exit 1; }
echo "tree $(git rev-parse --short HEAD) flags $FLAGS" > $O/prep-arm.txt
t0=$(date +%s)
echo "./.venv/bin/mojo build --target-accelerator gfx1100 serve/engine.mojo -I . -I kernels -I serve $FLAGS -o $O/engine-a" \
  | tools/build-many.sh nerkyor-engine > $O/engine-build.log 2>&1 || { echo "FAIL engine build: see $O/engine-build.log"; exit 1; }
[ -x $O/engine-a ] || { echo "FAIL engine build: no binary, see $O/engine-build.log"; exit 1; }
echo "engine built in $(( $(date +%s) - t0 )) s sha $(sha256sum $O/engine-a | cut -c1-16)" | tee -a $O/prep-arm.txt
for kind in kq q4; do
  t1=$(date +%s)
  rm -rf $O/pack-$kind
  .work/engine-pack "$A" $O/pack-$kind --$kind > $O/pack-$kind.log 2>&1 || { echo "FAIL pack $kind: see $O/pack-$kind.log"; exit 1; }
  [ -s $O/pack-$kind/index.txt ] || { echo "FAIL pack $kind: no index.txt"; exit 1; }
  echo "pack $kind built in $(( $(date +%s) - t1 )) s, $(du -sb $O/pack-$kind/pack.bin | cut -f1) bytes" | tee -a $O/prep-arm.txt
done
echo "PASS prep"
