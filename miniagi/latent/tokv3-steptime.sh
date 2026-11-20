#!/usr/bin/env bash
# tokv3-steptime: Metis trainer step time per vocabulary size, one gpu-wait job (prereg docs/plans/2026-11-20-tokv3-prereg.md).
#   tokv3-steptime.sh OUT_DIR TOK_DIR TEXT.txt     TOK_DIR/tok{V}.json for V in VS; TEXT = the text every arm encodes
# Needs OUT/../bin/r{S}v{V} (run.mojo with -D LAT_V=V LAT_S=S, the q2048r line otherwise). CPU part (encode, vocab) runs
# first, outside the queue; the script then runs itself inside the job (INJOB=1). Arm log: OUT/S-V-pass.log; summary
# OUT/steady.tsv "S V pass ms_per_step updates params_line". 60 updates per arm, STEADY over the last 40.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=$(realpath "${1:?OUT_DIR}"); TD=$(realpath "${2:?TOK_DIR}"); TX=$(realpath "${3:?TEXT}")
VS=${VS:-8192 12288 16384 24576}; Q=${BPEQ:-$O/../bpeq}; BIN=${BIN_DIR:-$O/../bin}
mkdir -p "$O"
if [ "${INJOB:-0}" = 0 ]; then
  for V in $VS; do
    [ -x "$BIN/r2048v$V" ] && [ -x "$BIN/r4096v$V" ] || fail build "$BIN/r{2048,4096}v$V missing"
    "$Q" encode "$TD/tok$V.json" "$TX" "$O/c$V.u16" > "$O/enc$V.log" || fail encode "$V"
    "$Q" vocab "$TD/tok$V.json" "$O/v$V.vocab" || fail vocab "$V"
  done
  echo "arms: 3 passes x 4 V x 60 updates, about 12 x (start + 60 x 0.17 s): under 10 GPU minutes"
  gpu-wait run --vram 22 --mem 16 --timeout 1500 --timed --label tokv3-steptime -- env INJOB=1 VS="$VS" BPEQ="$Q" BIN_DIR="$BIN" \
    bash "$(realpath "$0")" "$O" "$TD" "$TX" > "$O/job.log" 2>&1 || fail job "see $O/job.log"
  cat "$O/steady.tsv"; exit 0
fi
: > "$O/steady.tsv"
arm() {  # S V pass
  local S=$1 V=$2 P=$3 L=$O/$1-$2-$3.log; mkdir -p "$O/m-$S-$V-$P"
  "$BIN/r${S}v$V" toks 60 $((16384 / S)) 1 "$O/m-$S-$V-$P" 256 corpus="$O/c$V.u16" vocab="$O/v$V.vocab" seq="$S" lr=3e-4 warmup=30 \
    cool=0.2 zinit=1 warm=20 > "$L" 2>&1 || { echo "FAIL arm $S $V $P (see $L)"; return 1; }
  local ms n; ms=$(awk '/^STEADY/{print $3}' "$L"); n=$(awk '/^STEADY/{print $5}' "$L")
  [ -n "$ms" ] || { echo "FAIL arm $S $V $P: no STEADY line"; return 1; }
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$S" "$V" "$P" "$ms" "$n" "$(grep -m1 '^params' "$L" | cut -c1-200)" >> "$O/steady.tsv"
  rm -rf "$O/m-$S-$V-$P"
}
bad=0
for V in $VS; do arm 2048 "$V" 1 || bad=1; done
for V in $VS; do arm 4096 "$V" 1 || bad=1; done
for V in $(echo "$VS" | tr ' ' '\n' | tac); do arm 2048 "$V" 2 || bad=1; done
[ "$bad" = 0 ] && [ "$(wc -l < "$O/steady.tsv")" -eq 12 ] && echo "PASS steptime 12 arms" || { echo "FAIL steptime: arms missing"; exit 1; }
