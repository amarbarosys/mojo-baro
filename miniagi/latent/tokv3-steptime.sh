#!/usr/bin/env bash
# tokv3-steptime: Metis trainer step time per vocabulary size, one gpu-wait job (prereg docs/plans/2026-11-20-tokv3-prereg.md).
#   tokv3-steptime.sh OUT_DIR TOK_DIR TEXT.txt     TOK_DIR/tok{V}.json for V in VS; TEXT = the text every arm encodes
# Needs OUT/../bin/r{S}v{V} (run.mojo with -D LAT_V=V LAT_S=S, the q2048r line otherwise). CPU part (encode, vocab) runs
# first, outside the queue; the script then runs itself inside the job (INJOB=1). Arm log: OUT/S-V-round.log; summary
# OUT/steady.tsv "S V round ms_per_step updates loadavg1 sclk_MHz mclk_MHz watts params_line" (clocks and power: mean of
# the 1 s samples above 150 W, read from the card while the arm runs). 60 updates per arm, STEADY over the last 40.
# ROUNDS (4): the box is shared and a process start draws its own speed (24k read 183 and 217 ms at equal clocks), so
# arms interleave and the report takes the mean over starts. NO4096=1 leaves the S4096 arms out.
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
  echo "arms: ${ROUNDS:-4} rounds x 4 V at S2048 + half of them at S4096, 60 updates each, about 18 s per arm"
  gpu-wait run --vram 22 --mem 16 --timeout 1500 --timed --label tokv3-steptime -- env INJOB=1 VS="$VS" BPEQ="$Q" BIN_DIR="$BIN" \
    ROUNDS="${ROUNDS:-4}" NO4096="${NO4096:-0}" \
    bash "$(realpath "$0")" "$O" "$TD" "$TX" > "$O/job.log" 2>&1 || fail job "see $O/job.log"
  cat "$O/steady.tsv"; exit 0
fi
: > "$O/steady.tsv"
GD=$(for d in /sys/class/drm/card?/device; do [ "$(cat "$d/mem_info_vram_total")" -gt 20000000000 ] && echo "$d"; done | head -1)
arm() {  # S V pass
  local S=$1 V=$2 P=$3 L=$O/$1-$2-$3.log; mkdir -p "$O/m-$S-$V-$P"
  ( while :; do echo "$(awk '/\*/{print $2 + 0}' "$GD/pp_dpm_sclk") $(awk '/\*/{print $2 + 0}' "$GD/pp_dpm_mclk") $(awk '{printf "%.0f", $1 / 1e6}' "$GD"/hwmon/hwmon*/power1_average)"
      sleep 1; done > "$O/$S-$V-$P.clk" ) & local SP=$!
  "$BIN/r${S}v$V" toks 60 $((16384 / S)) 1 "$O/m-$S-$V-$P" 256 corpus="$O/c$V.u16" vocab="$O/v$V.vocab" seq="$S" lr=3e-4 warmup=30 \
    cool=0.2 zinit=1 warm=20 > "$L" 2>&1 || { kill $SP; echo "FAIL arm $S $V $P (see $L)"; return 1; }
  kill $SP; local clk; clk=$(awk '$3 > 150 {s += $1; m += $2; w += $3; k++} END {if (k) printf "%.0f\t%.0f\t%.0f", s / k, m / k, w / k; else printf "0\t0\t0"}' "$O/$S-$V-$P.clk")
  local ms n; ms=$(awk '/^STEADY/{print $3}' "$L"); n=$(awk '/^STEADY/{print $5}' "$L")
  [ -n "$ms" ] || { echo "FAIL arm $S $V $P: no STEADY line"; return 1; }
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$S" "$V" "$P" "$ms" "$n" "$(cut -d' ' -f1 /proc/loadavg)" "$clk" "$(grep -m1 '^params' "$L" | cut -c1-200)" >> "$O/steady.tsv"
  rm -rf "$O/m-$S-$V-$P"
}
bad=0; n=0; UP=$VS; DOWN=$(echo "$VS" | tr ' ' '\n' | tac | tr '\n' ' ')
for r in $(seq "${ROUNDS:-4}"); do  # S2048 every round, S4096 every second round; V order flips each round
  for V in $([ $((r % 2)) = 1 ] && echo "$UP" || echo "$DOWN"); do arm 2048 "$V" "$r" || bad=1; n=$((n + 1)); done
  [ $((r % 2)) = 1 ] || [ "${NO4096:-0}" = 1 ] || for V in $([ $((r % 4)) = 2 ] && echo "$UP" || echo "$DOWN"); do arm 4096 "$V" "$r" || bad=1; n=$((n + 1)); done
done
[ "$bad" = 0 ] && [ "$(wc -l < "$O/steady.tsv")" -eq "$n" ] && echo "PASS steptime $n arms" || { echo "FAIL steptime: arms missing"; exit 1; }
