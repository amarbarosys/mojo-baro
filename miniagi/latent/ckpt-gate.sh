#!/usr/bin/env bash
# ckpt-gate.sh OUT: the self-describing checkpoint, inside ONE gpu-wait job.
# 1 closure: train BIN 20 updates with ckpt=, extract the file, rebuild the trainer FROM THE EXTRACTED SOURCES with the
#   stored build line, run closure=: the rebuilt binary must reproduce the stored closure bpb exactly.
# 2 resume: 30 updates straight vs 20 + resume 10 from the extracted file: final params byte-identical.
# 3 planted fault: a closure run on a checkpoint whose params were changed must FAIL.
#   BIN=.work/latent63m/c512 C=corpus.u16 VC=q8k.vocab BUILD="-D ... -D LAT_S=512" miniagi/latent/ckpt-gate.sh OUT
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); M=${MOJO:-$R/.venv/bin/mojo}
BIN=${BIN:?}; C=${C:?}; VC=${VC:?}; BUILD=${BUILD:?build defines}
mkdir -p "$O"
k="toks"; a="32 7"; t="corpus=$C vocab=$VC seq=512 lr=1e-4"
[ -x "$R/.work/ckpt" ] || "$M" build "$R/miniagi/latent/ckpt.mojo" -o "$R/.work/ckpt" > "$O/ckpt-build.log" 2>&1 || fail build ckpt
(cd "$R" && LAT_BUILD="$BUILD" "$BIN" $k 20 $a "$O" 32 $t ckpt="$O/c20.gguf" > "$O/c20.log" 2>&1) || fail run c20
"$R/.work/ckpt" extract "$O/c20.gguf" "$O/x" > /dev/null || fail extract c20
mkdir -p "$O/x/k"; cp -r "$R/kernels/." "$O/x/k/"  # the vendored GPU GEMM library is the toolchain's, not ours
# shellcheck disable=SC2086
(cd "$O/x" && "$M" build miniagi/latent/run.mojo $(cat build) -I miniagi/latent -I miniagi/train -I k -o ../rebuilt > ../rebuild.log 2>&1) || fail rebuild "see $O/rebuild.log"
(cd "$R" && "$O/rebuilt" $k 0 $a - 32 $t closure="$O/x" > "$O/closure.log" 2>&1) || fail closure "$(grep CLOSURE "$O/closure.log")"
grep CLOSURE "$O/closure.log"
mkdir -p "$O/s30"
(cd "$R" && "$BIN" $k 30 $a "$O/s30" 32 $t > "$O/s30.log" 2>&1) || fail run s30
mkdir -p "$O/r10"
(cd "$R" && "$BIN" $k 10 $a "$O/r10" 32 $t resume="$O/x" > "$O/r10.log" 2>&1) || fail run r10
cmp -s "$O/s30/params.f32" "$O/r10/params.f32" && echo "PASS resume: 20 + 10 byte-identical to 30" || fail resume "params differ"
cp -r "$O/x" "$O/bad"; printf '\x00\x00\x80\x7f' | dd of="$O/bad/params.bin" bs=1 seek=4096 conv=notrunc 2>/dev/null
if (cd "$R" && "$O/rebuilt" $k 0 $a - 32 $t closure="$O/bad" > "$O/bad.log" 2>&1); then fail planted "closure passed a changed weight"; fi
echo "PASS planted: changed weight fails closure ($(grep -o 'CLOSURE.*' "$O/bad.log" | head -1))"
echo "PASS ckpt-gate"
