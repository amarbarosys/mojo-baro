#!/usr/bin/env bash
# E11b void check 2, the plumbing identity gate (protocol: AMDHQ
# docs/design/latent-os/06-experiments.md "## E11b:").
# usage: bench/e11b-plumbing.sh [OUT]      default OUT = .work/e11b/plumbing
# env:   ITEMS=path   items file (default: the stub fixture; bench/e11b/items.jsonl once it lands)
#        QUICK=N      first N dev items instead of 20 (verdict capped at UNVERIFIED)
#        LAYERS=a,b   sweep layers (default odd 11..29; anything else caps the verdict)
#        EXPLORE=1    skip the preflight check; best verdict UNVERIFIED, exit 3
#        E11B_BIN=p   prebuilt harness binary (gate-dryrun passes a bogus one); the default is built
#                     on the CPU before the gpu-wait re-exec. --vram 22: MAX pools ~90% of free VRAM.
# PASS: on 20 dev prompts at every sweep layer, ids tap-on == tap-off, I-L ids == arm 0 ids,
#       the residual read back after inject is byte-equal to the injected record for replace and
#       for mean(v, v), and a foreign vector does read back. Zero tolerance.
# Receipts: OUT/arm.txt, OUT/summary.txt, OUT/run.log; copied to exchange/receipts/E11B/plumbing/.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-.work/e11b/plumbing}
items=${ITEMS:-bench/e11b/fixtures/stub_items.jsonl}
quick=${QUICK:-0}
layers=${LAYERS:-11,13,15,17,19,21,23,25,27,29}
explore=${EXPLORE:-0}
bin=${E11B_BIN:-.work/e11b/harness}
fail() { echo "FAIL $1: $2"; exit 1; }
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  command -v gpu-wait >/dev/null || fail queue "gpu-wait not on PATH, this gate never runs bare"
  mkdir -p "$out" .work/e11b
  if [ "$bin" = .work/e11b/harness ]; then
    ./.venv/bin/mojo build --target-accelerator gfx1100 bench/e11b/e11b_harness.mojo -o "$bin" -I . -I kernels -I serve -I bench \
      -Xlinker -L.work/shim-build -Xlinker -lamarbaro_shim -Xlinker -rpath -Xlinker "$PWD/.work/shim-build" > "$out/build.log" 2>&1 \
      || fail build "$out/build.log"
  fi
  exec gpu-wait run --timeout 900 --vram 22 -- env ITEMS="$items" QUICK="$quick" LAYERS="$layers" EXPLORE="$explore" E11B_BIN="$bin" "$0" "$out"
fi
mkdir -p "$out" .work/e11b
if [ "$explore" = 1 ]; then echo "EXPLORE=1: preflight check skipped, verdict capped at UNVERIFIED"
else bench/preflight.sh --check || fail preflight "stamp does not match the tree; run bench/preflight.sh or set EXPLORE=1"; fi
[ -f "$items" ] || fail items "$items missing"
[ -x "$bin" ] || fail build "$bin missing: the build runs on the CPU before the queue, never inside the job"
pack=$(readlink -f .work/engine-pack-q4)
[ -f "$pack/pack.bin" ] || fail pack ".work/engine-pack-q4 does not resolve to a pack (lane-prep the worktree)"
packsha=$(sha256sum "$pack/pack.bin" | cut -c1-64)
limit=20; [ "$quick" != 0 ] && limit=$quick
rm -f "$out/arm.txt" "$out/summary.txt"
set +e
env E11B_STAGE=P E11B_ITEMS="$items" E11B_OUT="$out" E11B_SPLIT=dev E11B_LIMIT="$limit" E11B_LAYERS="$layers" \
  E11B_PACK_SHA="$packsha" E11B_COMMIT="$(git rev-parse --short HEAD)" E11B_DIRTY="$(git status --porcelain | tr '\n' ' ')" \
  "$bin" > "$out/run.log" 2>&1
rc=$?
set -e
{ echo "gate=e11b-plumbing quick=$quick explore=$explore layers=$layers limit=$limit job=${GPU_WAITING_ROOM_JOB}"; } >> "$out/arm.txt"
if [ -z "${GATE_DRYRUN:-}" ]; then
  mkdir -p exchange/receipts/E11B/plumbing
  for f in arm.txt summary.txt; do if [ -f "$out/$f" ]; then cp "$out/$f" exchange/receipts/E11B/plumbing/; fi; done
fi
[ -f "$out/arm.txt" ] && grep -q '^stage=P' "$out/arm.txt" || fail arm "harness never wrote its arm file, see $out/run.log"
if [ $rc -ne 0 ] || grep -q 'FAIL\|MISMATCH' "$out/run.log"; then
  grep -m5 'FAIL\|MISMATCH\|Error' "$out/run.log" || true
  fail plumbing "harness exit $rc, log $out/run.log"
fi
grep -q 'E11B PLUMBING IDENTITY OK' "$out/run.log" || fail plumbing "no OK line in $out/run.log (silent early exit)"
sum=$(grep '^stage=P' "$out/summary.txt")
n=$(echo "$sum" | sed -n 's/.* items=\([0-9]*\) .*/\1/p')
if [ "$explore" = 1 ] || [ "$quick" != 0 ] || [ "$layers" != 11,13,15,17,19,21,23,25,27,29 ] || [ "$n" != 20 ]; then
  echo "UNVERIFIED e11b-plumbing (explore=$explore quick=$quick items=$n): $sum"; exit 3
fi
echo "PASS e11b-plumbing: $sum"
