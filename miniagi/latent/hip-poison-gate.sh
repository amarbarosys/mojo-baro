#!/usr/bin/env bash
# hip-poison-gate.sh BIN MUT PARAMS CORPUS VOCAB [NEVAL 64] [SEQ 4096]: the eval-only run of the Metis trainer reads no
# never-written device memory (and nothing within 2 MiB past the end of a buffer). Three evals, about 30 s at S4096 b4,
# so run it inside a gpu-wait job (`gpu-wait run --shared --vram 14 --timeout 150 -- hip-poison-gate.sh ...`).
#   clean   BIN                              -> bpb C, finite
#   poison  BIN under hip_poison.c (0xFF)    -> bit-equal to C, and the shim reports allocs > 0 (the hook is live)
#   mutant  MUT under hip_poison.c           -> not a finite number (MUT = the same build with -D LAT_MUT=1: the rope sin
#                                               table is never written; shows that the poison arm can fail)
# Prints "PASS hip-poison ..." or "FAIL <step>: <reason>" (exit 1). The shim is built next to BIN.
set -uo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
BIN=${1:?BIN}; MUT=${2:?MUT}; P=${3:?PARAMS.f32}; C=${4:?CORPUS.u16}; VOC=${5:?VOCAB}; NE=${6:-64}; SEQ=${7:-4096}
H=$(cd "$(dirname "$0")" && pwd); SO=$(cd "$(dirname "$BIN")" && pwd)/libhippoison.so
[ -x "$BIN" ] && [ -x "$MUT" ] && [ -s "$P" ] && [ -s "$C" ] && [ -s "$VOC" ] || fail input "need $BIN $MUT $P $C $VOC"
cc -O2 -shared -fPIC -o "$SO" "$H/hip_poison.c" -ldl || fail build "hip_poison.c"
run() {  # run BIN [K=V ...]: sets bpb, shim (the POISON line), rc
  local b=$1 out; shift
  out=$(env "$@" "$b" toks 0 4 1 - "$NE" corpus="$C" vocab="$VOC" seq="$SEQ" init="$P" 2>&1); rc=$?
  bpb=$(echo "$out" | awk '$1 == "RESULT" {print $4}'); bpb=${bpb:-none}
  shim=$(echo "$out" | grep -E '^POISON|^FAIL poison' | tail -1)
  [ "$bpb" != none ] || echo "$out" | grep -v -E '^ *#[0-9]+ ' | tail -4
}
finite() { case $1 in none | nan | -nan | inf | -inf) return 1 ;; esac; }
run "$BIN" X=0; clean=$bpb; echo "clean  bpb=$clean rc=$rc"
finite "$clean" || fail clean "bpb=$clean"
run "$BIN" LD_PRELOAD="$SO"; echo "poison bpb=$bpb rc=$rc $shim"
n=$(echo "$shim" | sed -n 's/.*allocs=\([0-9]*\).*/\1/p')
[ "${n:-0}" -gt 0 ] || fail hook "the shim saw no allocation ($shim)"
[ "$bpb" = "$clean" ] || fail poison "$bpb != clean $clean: a read of never-written or past-the-end device memory (bisect: HIP_POISON_ONLY=K)"
run "$MUT" LD_PRELOAD="$SO"; echo "mutant bpb=$bpb rc=$rc $shim"
! finite "$bpb" || fail mutant "the LAT_MUT=1 build gave a finite $bpb under poison: the gate cannot fail"
echo "PASS hip-poison: $clean bit-equal under poison ($n buffers filled), mutant $bpb"
