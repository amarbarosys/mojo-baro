#!/usr/bin/env bash
# metis-twin-gate: two models in one spark process must each equal one model, and a KV handoff between them must equal
# one model decoding the whole prompt. Byte gate on ids (greedy, token-by-token prefill on every arm, n=64, 20 prompts).
#   bench/metis-twin-gate.sh SOLO_ENGINE TWIN_ENGINE PACK IDS_DIR OUT      (inside gpu-wait)
# Arms:
#   solo  SOLO_ENGINE (pre-twin build), one request per prompt                          -> reference ids
#   twin0 TWIN_ENGINE BARO_TWINS=2, engine 0, interleaved with engine 1 per prompt      -> == solo, 20/20
#   twin1 same process, engine 1                                                         -> == solo, 20/20
#   hand  engine 0 runs the prompt (n=1), engine 1 continues with kv_from 0, kv_keep L-1 -> == solo, 20/20
#   rev   engine 1 kv_from 1 kv_keep L-1 right after engine 1 ran ANOTHER prompt         -> != solo on >= 15/20
# twin0/twin1/hand/rev run in ONE process (one stdin), so state bleed between engines shows up as a twin mismatch.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
SOLO=${1:?SOLO_ENGINE}; TWIN=${2:?TWIN_ENGINE}; PACK=${3:?PACK}; IDS=${4:?IDS_DIR}; O=${5:?OUT}; N=64
mkdir -p "$O"
mapfile -t F < <(ls "$IDS"/p*.ids | sort)
[ "${#F[@]}" -eq 20 ] || fail ids "${#F[@]} prompt files in $IDS, want 20"
pj() { paste -sd, "$1"; }
run() {  # BIN REQ OUT [ENV...]
  local b=$1 r=$2 o=$3; shift 3
  env BARO_SERVE=1 BARO_PACK="$PACK" BARO_PREFILL_ROWS=0 BARO_NEURONS=0 "$@" "$b" < "$r" > "$o" 2> "$o.err" || fail run "$b exit $? (see $o.err)"
  grep -q '"ready":true' "$o" || fail ready "no ready line in $o"
  ! grep -q '"error"' "$o" || fail error "$(grep -m1 '"error"' "$o")"
}
toks() { grep '^{"id":'"$2"',"tok":' "$1" | sed 's/.*"tok":\([0-9]*\).*/\1/' | paste -sd' '; }

: > "$O/solo.req"; : > "$O/twin.req"
for i in "${!F[@]}"; do
  p=$(pj "${F[$i]}"); L=$(wc -l < "${F[$i]}"); j=$(( (i + 1) % 20 ))
  echo "{\"id\":$i,\"prompt\":[$p],\"n\":$N}" >> "$O/solo.req"
  echo "{\"id\":$((100 + i)),\"prompt\":[$p],\"n\":$N,\"engine\":0}" >> "$O/twin.req"
  echo "{\"id\":$((200 + i)),\"prompt\":[$p],\"n\":$N,\"engine\":1}" >> "$O/twin.req"
  echo "{\"id\":$((300 + i)),\"prompt\":[$p],\"n\":1,\"engine\":0}" >> "$O/twin.req"
  echo "{\"id\":$((400 + i)),\"prompt\":[$p],\"n\":$N,\"engine\":1,\"kv_from\":0,\"kv_keep\":$((L - 1))}" >> "$O/twin.req"
  echo "{\"id\":$((500 + i)),\"prompt\":[$(pj "${F[$j]}")],\"n\":1,\"engine\":1}" >> "$O/twin.req"
  echo "{\"id\":$((600 + i)),\"prompt\":[$p],\"n\":$N,\"engine\":1,\"kv_from\":1,\"kv_keep\":$((L - 1))}" >> "$O/twin.req"
done
run "$SOLO" "$O/solo.req" "$O/solo.out"
run "$TWIN" "$O/twin.req" "$O/twin.out" BARO_TWINS=2
grep -q '"twins":2' "$O/twin.out" || fail twins "ready line does not say twins:2 (read-back)"

t0=0; t1=0; h=0; rv=0
for i in "${!F[@]}"; do
  s=$(toks "$O/solo.out" $i)
  [ "$(echo "$s" | wc -w)" -eq $N ] || fail solo "prompt $i: $(echo "$s" | wc -w) ids, want $N"
  [ "$(toks "$O/twin.out" $((100 + i)))" = "$s" ] && t0=$((t0 + 1))
  [ "$(toks "$O/twin.out" $((200 + i)))" = "$s" ] && t1=$((t1 + 1))
  [ "$(toks "$O/twin.out" $((400 + i)))" = "$s" ] && h=$((h + 1))
  [ "$(toks "$O/twin.out" $((600 + i)))" != "$s" ] && rv=$((rv + 1))
done
echo "twin0 $t0/20 twin1 $t1/20 hand $h/20 rev-differs $rv/20" | tee "$O/verdict.txt"
[ $t0 -eq 20 ] && [ $t1 -eq 20 ] && [ $h -eq 20 ] && [ $rv -ge 15 ] || fail verdict "$(cat "$O/verdict.txt")"
echo "PASS metis-twin-gate" | tee -a "$O/verdict.txt"
