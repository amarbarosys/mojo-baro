#!/usr/bin/env bash
# One warm SQTT capture of one kernel of a lane test binary (its capture harness mode), then the wavewait json,
# classes and top stalls; the json is copied to the golden path. Same flow as bench/ww.sh with a test binary in place
# of the engine: the harness launches each kernel 14 times over enough rows that the traced WGP gets work, and
# rocprofv3 traces the 12th dispatch (warm clocks).
# usage: bench/feat/sample/ww.sh KERNEL_REGEX BINARY OUT GOLDEN.json [K=V ...]   (its own gpu-wait job)
#   WW_ALLOW_MISM=1 accepts a walk with mismatching packets (the count is in app.txt and arm.txt; read it before any verdict)
#   test_logit_shape: LS_WW=1   test_fuse_psv: FP_WW=1
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ $# -ge 4 ] || { echo "FAIL usage: bench/feat/sample/ww.sh KERNEL_REGEX BINARY OUT GOLDEN.json [K=V ...]"; exit 1; }
re=$1; bin=$(realpath "$2"); out=$(realpath -m "$3"); golden=$4; shift 4
lib=$(ls -d "$PWD"/.venv/lib/python*/site-packages/modular/lib); root=$(tools/wavewait --root)
rm -rf "$out"; mkdir -p "$out"
it=${WW_ITER:-12}
echo "regex $re binary $bin sha256 $(sha256sum "$bin" | cut -c1-16) knobs $* wavewait $(sed -n 's/^PIN=\([^;]*\).*/\1/p' tools/wavewait) iter $it tree $(git rev-parse --short HEAD)" > "$out/arm.txt"
ATT_SLIM=1 ATT_KERNEL="$re" ATT_EXTRA="--kernel-iteration-range [$it-$it]" ATT_TIMEOUT=${WW_TIMEOUT:-300} \
  "$root/tools/att-capture.sh" "$out/att" -- env LD_LIBRARY_PATH="$lib" "$@" "$bin" \
  > "$out/run.log" 2>&1 || { echo "FAIL capture: see $out/run.log"; exit 1; }
tools/wavewait app "$out/att" ${WW_ALLOW_MISM:+--allow-mism} > "$out/app.txt" 2>&1 || { echo "FAIL app: see $out/app.txt"; exit 1; }
d=$(awk -v r="$re" '$1 ~ r {print $NF; exit}' "$out/app.txt")
[ -n "$d" ] || { echo "FAIL app: no dispatch for $re, see $out/app.txt"; exit 1; }
tools/wavewait app "$out/att" --dispatch "$d" ${WW_ALLOW_MISM:+--allow-mism} --json > "$out/ww.json" || { echo "FAIL json"; exit 1; }
tools/wavewait app "$out/att" --dispatch "$d" ${WW_ALLOW_MISM:+--allow-mism} --by-class > "$out/classes.txt"
tools/wavewait app "$out/att" --dispatch "$d" ${WW_ALLOW_MISM:+--allow-mism} --causes --top 10 > "$out/top.txt"
waves=$(sed -n 's/^  "waves": \([0-9]*\).*/\1/p' "$out/ww.json" | head -1)
[ "${waves:-0}" -ge 1 ] || { echo "FAIL ww: $re traced 0 waves (a single workgroup can land outside the traced WGP), see $out/app.txt"; exit 1; }
cp "$out/ww.json" "$golden"
grep -E '^(spill|barrier|vmem load) ' "$out/classes.txt" || true
echo "PASS ww: $re waves $waves golden $golden"
