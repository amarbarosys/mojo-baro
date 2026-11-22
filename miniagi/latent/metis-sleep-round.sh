#!/usr/bin/env bash
# metis-sleep-round: the arms of the Metis sleep round, one seed per call (prereg docs/plans/2026-11-21-metis-sleep-prereg.md).
#   metis-sleep-round.sh corpora              A1 = W episodes the filter keeps; A0 = the same number drawn from all W episodes
#   metis-sleep-round.sh arm A0|A1|A3 SEED    600 updates from the x4096 params, then export + gates (A3, UNREGISTERED:
#                                             episodes = A1's + the app-toolset rows of apptoolgen.sh; the app check runs
#                                             in both tool sets for every arm)
#   metis-sleep-round.sh a2 SEED              from A1 SEED: up to 3 dream rounds (writer = the round's frozen model, answers
#                                             by the frozen start model, same checker and filter), 200 updates each, a round
#                                             kept only if the dev split (16 rows) rises, else rolled back; then gates
#   metis-sleep-round.sh gates DIR            export, test_bpb, toolgate 56, dev 16, app replica for DIR/m/params.f32
# Work dir .work/sleep (W tasks in w/, checked wake episodes wake/chk.jsonl). Every step writes DIR/DONE.<step>; a step
# whose marker exists is skipped, so a call can be repeated after a failure.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
cd "$(dirname "$0")/../.."
L=miniagi/latent; S=.work/sleep; PO=${PORTOFF:-0};  # PORTOFF: parallel drivers use disjoint server ports
 START=${START:-.work/mx/run/m/params.f32};  # START + TAG env: an arm from another checkpoint into arm-TAG dirs
 SQ8=.work/mx/gate/metis-73m-x4096.q8_0.gguf

gates() {  # DIR
  local D=$1 G=$1/gate; mkdir -p "$G"
  [ -f "$D/DONE.export" ] && [ -s "$G/metis.gguf" ] || { $L/metis-sleep.sh export "$D/m/params.f32" "$G/metis.gguf" && touch "$D/DONE.export"; }
  [ -f "$D/DONE.bpb" ] || { $L/metis-sleep.sh bpb "$D/m/params.f32" "$G/bpb" && touch "$D/DONE.bpb"; }
  [ -f "$D/DONE.tool" ] || { PORT=$((8795 + PO)) $L/metis-sleep.sh ${GATE_MODE:-toolgate} "$G/metis.gguf" "$G/tool" && touch "$D/DONE.tool"; }  # GPU default again (2026-11-22, card free); GATE_MODE=toolgate-cpu for CPU F32
  [ -f "$D/DONE.dev" ] || { PORT=$((8795 + PO)) $L/metis-sleep.sh ${GATE_MODE:-toolgate} "$G/metis.gguf" "$G/dev" dev && touch "$D/DONE.dev"; }
  [ -f "$D/DONE.app" ] || { PORT=$((8799 + PO)) $L/metis-appcheck.sh "$G/metis.gguf" "$G/app" > /dev/null && touch "$D/DONE.app"; }
  [ -f "$D/DONE.appx" ] || { TOOLSET=app PORT=$((8798 + PO)) $L/metis-appcheck.sh "$G/metis.gguf" "$G/appx" > /dev/null && touch "$D/DONE.appx"; }
  rm -f "$G/metis.gguf"  # F32 export, remade from m/params.f32 on demand; the Q8_0 copy stays (writer, phone)
  echo "GATES $D bpb $(cut -d' ' -f2 "$G/bpb/bpb.txt") tool $(cat "$G/tool/gate.txt") dev $(cat "$G/dev/gate.txt") app $(cut -d' ' -f2- "$G/app/summary.txt") | $(cut -d' ' -f2- "$G/appx/summary.txt")"
}

case "${1:?corpora | arm | a2 | gates}" in
corpora)
  [ -s $S/wake/chk.jsonl ] || fail input "$S/wake/chk.jsonl"
  $L/metis-wake.sh corpus $S/wake/chk.jsonl '.keep' $S/a1.u16
  n=$(wc -l < $S/a1.u16.rows)
  $L/metis-wake.sh corpus $S/wake/chk.jsonl 'true' $S/a0.u16 "$n" 1
  jq -s '{rows: length, keep: (map(select(.keep)) | length), pass: (map(select(.pass)) | length)}' -c $S/a0.u16.rows
  [ -s $S/approws/app.u16 ] || fail input "$S/approws/app.u16 (apptoolgen.sh rows + render + metis-wake corpus)"
  cat $S/a1.u16 $S/approws/app.u16 > $S/a3.u16; echo "a3 $(( $(stat -c %s $S/a3.u16) / 2 )) ids (a1 + app rows)" ;;
arm)
  A=${2:?A0|A1|A3|A4|A5} SD=${3:?SEED}; D=$S/${A,,}${TAG:-}.s$SD; a=${A,,}
  EM=0.3; [ "$A" = A5 ] && EM=0.5  # A5: rehearsal 50%, its episode corpus = A1 + golden reference rows at 3:2 (amendment 1)
  if [ "$A" = A6 ] || [ "$A" = A7 ] || [ "$A" = A8 ]; then  # amendment 3: K5a = frozen base + rank-64 expert, KL 1/3 to the start, folded into merged.f32; A7 (amendment 4) = same, KL 0
    KD=0.3333333; [ "$A" = A7 ] && KD=0
    a=a1; [ "$A" = A8 ] && a=a3  # A8 (amendment 5): expert path on the A3 data
    [ -f "$D/DONE.train" ] || { SLEEPBIN=q2048x XR=64 FREEZE=1 XKD=$KD XMERGE=1 EMIX=$EM $L/metis-sleep.sh train "$D" $START $S/$a.u16 "$SD" 600 \
      && [ -s "$D/m/merged.f32" ] && mv "$D/m/params.f32" "$D/m/base.f32" && mv "$D/m/merged.f32" "$D/m/params.f32" && touch "$D/DONE.train"; } || fail train "$A s$SD (no dense fallback)"
    cmp -s "$D/m/base.f32" $START && echo "$A s$SD base unchanged (frozen): OK" || fail frozen "$A s$SD base params moved"
  fi
  [ -f "$D/DONE.train" ] || { EMIX=$EM $L/metis-sleep.sh train "$D" $START $S/$a.u16 "$SD" 600 && touch "$D/DONE.train"; }
  gates "$D" ;;
a2)
  SD=${2:?SEED}; B=$S/a1.s$SD; [ -f "$B/DONE.dev" ] || fail input "A1 seed $SD not gated ($B)"
  [ -s $S/falsifier/verdict.txt ] || fail falsifier "run 'metis-sleep-round.sh falsify' before A2 (amendment 1)"
  grep -q '^PASS' $S/falsifier/verdict.txt || { echo "a2 s$SD NOT RUN: $(cat $S/falsifier/verdict.txt)"; exit 0; }
  prev=$B; pdev=$(jq .used "$B/gate/dev/gate.txt"); echo "a2 s$SD start from $B dev $pdev"
  for r in 1 2 3; do
    D=$S/a2.s$SD/r$r; mkdir -p "$D"
    [ -f "$D/DONE.dream" ] || { NGL=0 P=8 PORT=$((8780 + SD)) $L/metis-wake.sh dream "$prev/gate/metis.q8_0.gguf" $S/w "$D/tasks.jsonl" 150 $((SD * 10 + r)) \
      2> "$D/dream.log" && touch "$D/DONE.dream"; }
    [ -f "$D/DONE.sample" ] || { NGL=0 P=8 K=8 PORT=$((8783 + SD)) CACHE=$PWD/$S/toolcache $L/metis-wake.sh sample $SQ8 "$D/tasks.jsonl" "$D/ep.jsonl" \
      > "$D/sample.log" 2>&1 && touch "$D/DONE.sample"; }
    $L/metis-wake.sh check "$D/ep.jsonl" "$D/chk.jsonl" $S/w > "$D/check.txt"
    $L/metis-wake.sh corpus "$D/chk.jsonl" '.keep' "$D/d.u16" > "$D/corpus.txt"
    [ "$(stat -c %s "$D/d.u16")" -ge 65536 ] || { echo "a2 s$SD r$r: dreams too few ($(tail -1 "$D/corpus.txt")), round skipped"; continue; }
    [ -f "$D/DONE.train" ] || { $L/metis-sleep.sh train "$D" "$prev/m/params.f32" "$D/d.u16" "$SD" 200 && touch "$D/DONE.train"; }
    mkdir -p "$D/gate"
    [ -f "$D/DONE.export" ] || { $L/metis-sleep.sh export "$D/m/params.f32" "$D/gate/metis.gguf" && touch "$D/DONE.export"; }
    [ -f "$D/DONE.dev" ] || { $L/metis-sleep.sh ${GATE_MODE:-toolgate} "$D/gate/metis.gguf" "$D/gate/dev" dev && touch "$D/DONE.dev"; }
    [ -s "$D/gate/metis.q8_0.gguf" ] || LD_LIBRARY_PATH=$HOME/Models/llama.cpp/build/bin $HOME/Models/llama.cpp/build/bin/llama-quantize \
      "$D/gate/metis.gguf" "$D/gate/metis.q8_0.gguf" Q8_0 > "$D/gate/q8.log" 2>&1
    rm -f "$D/gate/metis.gguf"
    dv=$(jq .used "$D/gate/dev/gate.txt")
    if [ "$dv" -gt "$pdev" ]; then echo "a2 s$SD r$r KEEP dev $pdev -> $dv"; prev=$D; pdev=$dv
    else echo "a2 s$SD r$r ROLLBACK dev $dv <= $pdev"; fi
    echo "$r $dv $pdev $prev" >> $S/a2.s$SD/rounds.txt
  done
  F=$S/a2.s$SD/final; mkdir -p "$F/m"; cp "$prev/m/params.f32" "$F/m/params.f32"; echo "$prev" > "$F/from.txt"
  gates "$F" ;;
gates) gates "${2:?DIR}" ;;
falsify)  # amendment 1: REM falsified when the top 4 normalised dream questions cover > 70% of the kept dreams
  F=$S/falsifier/dreams.jsonl; [ -s "$F" ] || fail input "$F (metis-wake.sh dream START W F 100 99)"
  jq -r .q "$F" | tr 'A-Z' 'a-z' | sed -E 's/[0-9]+/0/g' | awk '{for (i = 1; i <= NF; i++) if ($i ~ /[\/._]/) $i = "<p>"; print}' > $S/falsifier/norm.txt
  n=$(wc -l < $S/falsifier/norm.txt); top=$(sort $S/falsifier/norm.txt | uniq -c | sort -rn | head -4 | awk '{s += $1} END {print s + 0}')
  tri=$(awk '{for (i = 1; i + 2 <= NF; i++) {t[$i " " $(i+1) " " $(i+2)]++; n++}} END {printf "%.3f", (n ? length(t) / n : 0)}' $S/falsifier/norm.txt)
  v=PASS; [ $((top * 100)) -gt $((n * 70)) ] && v=FALSIFIED
  echo "$v top4 $top of $n kept dreams ($((top * 100 / (n > 0 ? n : 1)))%), distinct 3-gram ratio $tri, written 100" | tee $S/falsifier/verdict.txt ;;
*) fail cmd "$1" ;;
esac
