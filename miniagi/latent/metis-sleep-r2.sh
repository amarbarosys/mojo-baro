#!/usr/bin/env bash
# metis-sleep-r2: dream arms of sleep round 2 (docs/plans/2026-11-22-metis-sleep-surgery-prereg.md), phone tools.
#   metis-sleep-r2.sh pools          dream pools: T1 shared (writer A8 s1), D1 failure replay, D2 counterfactual, D4 shuffled,
#                                    X1 union (writers A8 s1 + A8 s2, the twins), X0 own-writer control of X1's size
#   metis-sleep-r2.sh night K        consecutive night K (2..): dreams + answers from night K-1, start = its merged params
#   metis-sleep-r2.sh arm ARM SEED   A8 expert recipe (frozen base, rank-64, KL 1/3, 600 updates) from A8 s1 on the arm's
#                                    pool corpus, then the sleep gates + phonegate (dev 16 / test 48)
# Answers in every pool come from the frozen start model (A8 s1 Q8_0), TEMP 0.7, K 4; checker = phonegate score.jq.
# Pools are built once and shared by all seeds (T1: arms differ only in what they do with the dreams).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
cd "$(dirname "$0")/../.."
L=miniagi/latent; S=.work/r2; A1=.work/sleep/a8-p1.s1; A2=.work/sleep/a8-p1.s2; SQ8=$A1/gate/metis.q8_0.gguf; N=${N:-400}
mkdir -p $S/pool

pool() {  # NAME WRITER.gguf SEED [KINDS]: dream N + sample + check + corpus, once
  local P=$S/pool/$1
  mkdir -p "$P"; [ -f "$P/DONE" ] && return 0
  KINDS=${4:-} PORT=8870 $L/metis-appdream.sh dream "$2" "$P/t.jsonl" "$N" "$3" 2> "$P/dream.log"
  PORT=8871 $L/metis-appdream.sh sample ${SAMPLER:-$SQ8} "$P/t.jsonl" "$P/ep.jsonl" 2> "$P/sample.log"
  $L/metis-appdream.sh check "$P/ep.jsonl" "$P/chk.jsonl" > "$P/check.txt"
  touch "$P/DONE"
}
corpus() {  # NAME CHK.jsonl
  local P=$S/pool/$1; [ -s "$P/d.u16" ] || $L/metis-wake.sh corpus "$2" '.keep' "$P/d.u16" > "$P/corpus.txt"
}

case "${1:?pools | sweep | arm}" in
pools)
  pool t1 $A1/gate/metis.q8_0.gguf 11; corpus t1 $S/pool/t1/chk.jsonl
  # D1: kinds weighted by the start model's phonegate dev misses (dev only; test untouched): weight 1 + 4 x misses
  head -16 .work/pg/base/a8-1.a/rows.jsonl | jq -c '{q, want, cards, answer}' | while read -r r; do
    ok=$(jq -f $L/phonegate/score.jq <<< "$r"); w=$(jq -r .want <<< "$r"); q=$(jq -r .q <<< "$r" | tr 'A-Z' 'a-z')
    k=$w; [ "$w" = phone ] && case "$q" in *batter*|*charg*) k=battery ;; *clip*|*copied*|*paste*) k=clipboard ;; *) k=location ;; esac
    echo "$k $ok"; done > $S/pool/d1.miss
  kinds=$(for k in now battery location clipboard calc note_save note_list memory_add web_search skill_read; do
    m=$(awk -v k=$k '$1 == k && $2 == "false"' $S/pool/d1.miss | wc -l); for _ in $(seq $((1 + 4 * m))); do printf '%s ' $k; done; done)
  echo "$kinds" > $S/pool/d1.kinds
  pool d1 $A1/gate/metis.q8_0.gguf 12 "$kinds"; corpus d1 $S/pool/d1/chk.jsonl
  # D2: T1's kept dreams with every digit run replaced (seeded), re-sampled and re-checked by the real tools
  if [ ! -f $S/pool/d2/DONE ]; then
    mkdir -p $S/pool/d2
    i=0; jq -c 'select(.keep) | {fam, kind, want, q}' $S/pool/t1/chk.jsonl | while read -r t; do
        i=$((i + 1))
        q=$(jq -r .q <<< "$t" | awk -v s=$((1300 + i)) 'BEGIN {srand(s)} {o = ""; while (match($0, /[0-9]+/)) {n = int(rand() * 10 ^ RLENGTH); if (n < 1) n = 7; o = o substr($0, 1, RSTART - 1) n; $0 = substr($0, RSTART + RLENGTH)} print o $0}')
        jq -c --arg q "$q" '.q = $q | .fam = ("cf:" + .fam)' <<< "$t"; done | jq -sc 'unique_by(.q)[]' > $S/pool/d2/t.jsonl
    PORT=8871 $L/metis-appdream.sh sample $SQ8 $S/pool/d2/t.jsonl $S/pool/d2/ep.jsonl 2> $S/pool/d2/sample.log
    $L/metis-appdream.sh check $S/pool/d2/ep.jsonl $S/pool/d2/chk.jsonl > $S/pool/d2/check.txt; touch $S/pool/d2/DONE
  fi
  corpus d2 $S/pool/d2/chk.jsonl
  # D4: T1's kept episodes, final answer (text after the last </think>) moved to another episode of the same kind
  mkdir -p $S/pool/d4
  [ -s $S/pool/d4/chk.jsonl ] || jq -sc '[.[] | select(.keep)] | group_by(.kind)[] | . as $g | length as $n
    | [range(0; $n) as $i | $g[$i] | (.text | split("</think>\n")) as $p
       | ($g[($i + 1) % $n].text | split("</think>\n") | last) as $o | .text = (($p[:-1] | join("</think>\n")) + "</think>\n" + $o)] | .[]' \
    $S/pool/t1/chk.jsonl > $S/pool/d4/chk.jsonl
  corpus d4 $S/pool/d4/chk.jsonl
  # X1: the twins write (A8 s1 = T1's pool, A8 s2 = its own pool), union of kept; X0: A8 s1 writes a second pool, union with T1
  pool x2 $A2/gate/metis.q8_0.gguf 21; pool x0b $A1/gate/metis.q8_0.gguf 31
  mkdir -p $S/pool/x1 $S/pool/x0
  cat $S/pool/t1/chk.jsonl $S/pool/x2/chk.jsonl > $S/pool/x1/chk.jsonl; corpus x1 $S/pool/x1/chk.jsonl
  cat $S/pool/t1/chk.jsonl $S/pool/x0b/chk.jsonl > $S/pool/x0/chk.jsonl; corpus x0 $S/pool/x0/chk.jsonl
  for p in t1 d1 d2 d4 x2 x0b x1 x0; do
    echo "$p kept $(jq -s 'map(select(.keep)) | length' $S/pool/$p/chk.jsonl) ids $(( $(stat -c %s $S/pool/$p/d.u16 2>/dev/null || echo 0) / 2 )) tri $(jq -r 'select(.keep) | .q' $S/pool/$p/chk.jsonl | tr 'A-Z' 'a-z' \
      | awk '{for (i = 1; i + 2 <= NF; i++) {t[$i " " $(i+1) " " $(i+2)]++; n++}} END {printf "%.3f", (n ? length(t) / n : 0)}')"
  done | tee $S/pool/summary.txt ;;
sweep)  # dream count 4x: two more A8 s1 pools (seeds 41, 51), union with t1 + x0b (1x = d0, 2x = x0)
  pool x4a $A1/gate/metis.q8_0.gguf 41; pool x4b $A1/gate/metis.q8_0.gguf 51
  mkdir -p $S/pool/x4; cat $S/pool/{t1,x0b,x4a,x4b}/chk.jsonl > $S/pool/x4/chk.jsonl; corpus x4 $S/pool/x4/chk.jsonl
  echo "x4 kept $(jq -s 'map(select(.keep)) | length' $S/pool/x4/chk.jsonl) ids $(( $(stat -c %s $S/pool/x4/d.u16) / 2 ))" | tee -a $S/pool/summary.txt ;;
arm)
  A=${2:?arm} SD=${3:?SEED}; D=.work/sleep/r2-${A}.s$SD; C=$S/pool/${A}/d.u16; [ "$A" = d0 ] && C=$S/pool/t1/d.u16
  P0=${START_PARAMS:-$A1/m/params.f32}; [ -n "${CORPUS:-}" ] && C=$CORPUS  # S1: START_PARAMS = ablated A8 s1, CORPUS = x0 pool
  [ -s "$C" ] || fail input "$C (run pools first)"
  if [ ! -f "$D/DONE.train" ]; then
    SLEEPBIN=q2048x XR=64 FREEZE=1 XKD=0.3333333 XMERGE=1 EMIX=0.3 $L/metis-sleep.sh train "$D" $P0 "$C" "$SD" "${STEPS:-600}" \
      && [ -s "$D/m/merged.f32" ] && mv "$D/m/params.f32" "$D/m/base.f32" && mv "$D/m/merged.f32" "$D/m/params.f32" && touch "$D/DONE.train" || fail train "$A s$SD"
    cmp -s "$D/m/base.f32" $P0 || fail frozen "$A s$SD base moved"
  fi
  [ -n "${NOGATE:-}" ] && { echo "R2 $A s$SD trained (gates later, serial)"; exit 0; }
  PORTOFF=$(( SD * 20 )) START=$P0 .work/r2/sleep-round.sh gates "$D" | tail -1
  [ -s "$D/gate/pg/rows.jsonl" ] || TOOLSET=app CASES=$L/phonegate/all.tsv NGL=99 PORT=$((8860 + SD)) $L/metis-appcheck.sh "$D/gate/metis.q8_0.gguf" "$D/gate/pg" > /dev/null
  echo "R2 $A s$SD pg $(jq -f $L/phonegate/score.jq "$D/gate/pg/rows.jsonl" | grep -c true)/64 test $(tail -n +17 "$D/gate/pg/rows.jsonl" | jq -f $L/phonegate/score.jq | grep -c true)/48" ;;
night)  # NIGHT K: consecutive sleep from r2x0 (night 1 = r2-x0.s1); writer + sampler = night K-1, 2x dreams (2 pools), seed 1
  K=${2:?night}; PREV=.work/sleep/r2-x0.s1; [ "$K" -gt 2 ] && PREV=.work/sleep/r2-n$((K - 1)).s1
  [ -f "$PREV/DONE.train" ] || fail prev "$PREV"; W=$PREV/gate/metis.q8_0.gguf
  SAMPLER=$W pool n${K}a $W $((100 * K + 1)); SAMPLER=$W pool n${K}b $W $((100 * K + 2))
  mkdir -p $S/pool/n$K; cat $S/pool/n${K}{a,b}/chk.jsonl > $S/pool/n$K/chk.jsonl; corpus n$K $S/pool/n$K/chk.jsonl
  START_PARAMS=$PREV/m/params.f32 CORPUS=$S/pool/n$K/d.u16 "$0" arm n$K 1 ;;
star)  # self-STaR (docs/plans/2026-11-23-metis-self-star-prereg.md): POOLS (n2) failures retried with / without the tool hint, TAG names the round
  W=.work/sleep/r2-x0.s1/gate/metis.q8_0.gguf; T=${TAG:-star}; Q=$S/pool/$T; mkdir -p $Q; PL=$(for p in ${POOLS:-n2}; do echo $S/pool/$p/chk.jsonl; done)
  jq -c 'select(.keep | not) | {fam, kind, want, q}' $PL | sort -u > $Q/fail.jsonl
  jq -c '. + {hint: "the right tool is \(.want)."}' $Q/fail.jsonl > $Q/hint.jsonl
  for a in hint fail; do
    [ -s $Q/$a.chk.jsonl ] && continue
    PORT=8871 $L/metis-appdream.sh sample $W $Q/$a.jsonl $Q/$a.ep.jsonl 2> $Q/$a.sample.log
    $L/metis-appdream.sh check $Q/$a.ep.jsonl $Q/$a.chk.jsonl > $Q/$a.check.txt
  done
  leak=$(jq -r 'select(.keep) | .text' $Q/hint.chk.jsonl | grep -c 'Hint:' || true); [ "$leak" -eq 0 ] || fail leak "$leak kept texts carry the hint"
  kh=$(jq -s 'map(select(.keep)) | length' $Q/hint.chk.jsonl); kf=$(jq -s 'map(select(.keep)) | length' $Q/fail.chk.jsonl)
  n=$(( kh < kf ? kh : kf )); echo "star tasks $(wc -l < $Q/fail.jsonl) kept hinted $kh unhinted $kf extra $n" | tee $Q/summary.txt
  [ "$kh" -gt "$kf" ] || echo "star R NOT EXERCISED: hinted keep $kh <= unhinted $kf" | tee -a $Q/summary.txt
  for a in r c; do
    f=hint; [ $a = c ] && f=fail; mkdir -p $Q/$a
    { jq -c 'select(.keep)' $PL
      jq -c 'select(.keep)' $Q/$f.chk.jsonl | awk 'BEGIN {srand(7)} {print rand() "\t" $0}' | sort -k1,1 | cut -f2- | head -n $n; } > $Q/$a/chk.jsonl
    [ -s $Q/$a/d.u16 ] || $L/metis-wake.sh corpus $Q/$a/chk.jsonl '.keep' $Q/$a/d.u16 > $Q/$a/corpus.txt
  done
  for a in r c; do START_PARAMS=.work/sleep/r2-x0.s1/m/params.f32 CORPUS=$Q/$a/d.u16 "$0" arm $T$a 1; done ;;
*) fail cmd "$1" ;;
esac
