#!/usr/bin/env bash
# usage: bench/feat/sample/check.sh LANE_ENGINE BASE_ENGINE PACK OUTDIR   (ONE gpu-wait job; env goes inside it)
# Lane features items 1, 2, 10: real BARO_SERVE=1 request lines to the lane-built dense engine, 20 mtp-prompts,
# fixed N ids per request (bench/min16k.sh exemption: fixed-length id comparison), window 16384, "spec":false.
#   base  BASE_ENGINE (built from 652dcfd) on arms ctrl and gctrl: the identity reference and the source of the
#         first generated token per prompt (the bias arms ban it)
#   lane  LANE_ENGINE on ctrl, gctrl, off (every new field explicit at its off value), and one armed arm per stage:
#         bias dry sigma typical xtc dyn dola (T 0.7, seed 1234) and gbias (greedy, ban)
# Verdicts (a missing done line, a set fail word or a wrong shape word is FAIL, never skipped):
#   PASS stage=S changed=k/20 shape=<done word>   k >= 1 ids differ from ctrl, every done line carries the word
#   PASS inert: 20/20 ids and path equal to base 652dcfd   ctrl, gctrl and off equal to base
# The bias arms also demand that the banned token is absent from every armed output.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ $# -eq 4 ] || { echo "FAIL args: LANE_ENGINE BASE_ENGINE PACK OUTDIR"; exit 1; }
lane=$(realpath "$1"); base=$(realpath "$2"); pack=$(realpath "$3"); out=$(realpath -m "$4")
. bench/min16k.sh; min16k 16384 16000
N=${N:-64}; SEED=1234; T=0.7
read -r -a prompts <<< "$(echo bench/mtp-prompts/p[0-9][0-9]-*.tokens)"; np=${#prompts[@]}
mkdir -p "$out"
echo "lane $(sha256sum "$lane" | cut -c1-16) base $(sha256sum "$base" | cut -c1-16) pack $pack N $N prompts $np tree $(git rev-parse --short HEAD)" > "$out/arm.txt"
ptext() { tr -s ' \n' ',,' < "$1" | sed 's/,$//'; }
# arm index: 1 ctrl, 2 gctrl, 3 off, 4 bias, 5 dry, 6 sigma, 7 typical, 8 xtc, 9 dyn, 10 dola, 11 gbias, 12 dola alpha 0 greedy, 13 dola layer 8
req() {  # file arm prompt-index extra-json-fields
  printf '{"id":%d,"prompt":[%s],"n":%d,"spec":false,%s}\n' "$(( $2 * 100 + $3 ))" "$(ptext "${prompts[$(( $3 - 1 ))]}")" "$N" "$4" >> "$1"
}
SAMP="\"temperature\":$T,\"seed\":$SEED"
GREEDY="\"temperature\":0"
OFF="$SAMP,\"typical_p\":1.0,\"top_n_sigma\":0,\"dynatemp_range\":0,\"dry_multiplier\":0,\"xtc_probability\":0,\"psv_scale\":0,\"dola_layer\":-1"
run() {  # label engine reqfile
  local l=$1 bin=$2 r=$3
  env BARO_PACK="$pack" BARO_SERVE=1 BARO_TMAX=16384 BARO_SPEC=0 "$bin" < "$r" > "$out/$l.out" 2> "$out/$l.err" || { echo "FAIL $l: engine exit, see $out/$l.err"; exit 1; }
  grep -q '"ready": *true' "$out/$l.out" || { echo "FAIL $l: no ready line"; exit 1; }
}
ids_of() {  # file id -> space separated token ids
  sed -n "s/^{\"id\":$2,\"tok\":\([-0-9]*\)}.*/\1/p" "$1" | tr '\n' ' '
}
done_of() {  # file id key -> value of a done-line key ("" if absent)
  local line
  line=$(grep "^{\"id\":$2,\"done\":true" "$1" || true)
  sed -n "s/.*\"$3\":\"\{0,1\}\([^\",}]*\).*/\1/p" <<< "$line" | head -1
}
: > "$out/req-base.jsonl"
for i in $(seq 1 "$np"); do req "$out/req-base.jsonl" 1 "$i" "$SAMP"; req "$out/req-base.jsonl" 2 "$i" "$GREEDY"; done
run base "$base" "$out/req-base.jsonl"
declare -a first_s first_g
: > "$out/req-lane.jsonl"
for i in $(seq 1 "$np"); do
  s1=$(ids_of "$out/base.out" "$((100 + i))"); g1=$(ids_of "$out/base.out" "$((200 + i))")
  first_s[$i]=${s1%% *}; first_g[$i]=${g1%% *}
  [ -n "${first_s[$i]}" ] && [ -n "${first_g[$i]}" ] || { echo "FAIL base: no tokens for prompt $i"; exit 1; }
  req "$out/req-lane.jsonl" 1 "$i" "$SAMP"
  req "$out/req-lane.jsonl" 2 "$i" "$GREEDY"
  req "$out/req-lane.jsonl" 3 "$i" "$OFF"
  req "$out/req-lane.jsonl" 4 "$i" "$SAMP,\"logit_bias\":[[${first_s[$i]},-100]]"
  req "$out/req-lane.jsonl" 5 "$i" "$SAMP,\"dry_multiplier\":${DRY_MULT:-20},\"dry_allowed_length\":${DRY_LEN:-1}"
  req "$out/req-lane.jsonl" 6 "$i" "$SAMP,\"top_n_sigma\":0.5"
  req "$out/req-lane.jsonl" 7 "$i" "$SAMP,\"typical_p\":0.3"
  req "$out/req-lane.jsonl" 8 "$i" "$SAMP,\"xtc_probability\":1.0,\"xtc_threshold\":0.1"
  req "$out/req-lane.jsonl" 9 "$i" "$SAMP,\"dynatemp_range\":0.5,\"dynatemp_exponent\":1.0"
  req "$out/req-lane.jsonl" 10 "$i" "$SAMP,\"dola_layer\":${DOLA_LAYER:-24},\"dola_alpha\":1.0,\"dola_beta\":0.1"
  req "$out/req-lane.jsonl" 11 "$i" "$GREEDY,\"logit_bias\":[[${first_g[$i]},-100]]"
  req "$out/req-lane.jsonl" 12 "$i" "$GREEDY,\"dola_layer\":${DOLA_LAYER:-24},\"dola_alpha\":0,\"dola_beta\":0.1"
  req "$out/req-lane.jsonl" 13 "$i" "$SAMP,\"dola_layer\":${DOLA_LAYER2:-8},\"dola_alpha\":1.0,\"dola_beta\":0.1"
done
run lane "$lane" "$out/req-lane.jsonl"
rc=0
nb=$(grep -c '"done": *true' "$out/base.out" || true); nl=$(grep -c '"done": *true' "$out/lane.out" || true)
[ "$nb" = "$(( np * 2 ))" ] || { echo "FAIL base: $nb of $(( np * 2 )) done lines"; exit 1; }
[ "$nl" = "$(( np * 13 ))" ] || { echo "FAIL lane: $nl of $(( np * 13 )) done lines"; exit 1; }
if grep -qE '"fail": *[1-9]' "$out/base.out" "$out/lane.out"; then echo "FAIL: a done line carries a set fail word"; exit 1; fi
stage() {  # name arm key word bias-kind (0 none, 1 sampled ban, 2 greedy ban)
  local name=$1 a=$2 key=$3 word=$4 bk=$5 k=0 i bad_word=0 banned=0 ids ban
  for i in $(seq 1 "$np"); do
    ids=$(ids_of "$out/lane.out" "$((a * 100 + i))")
    [ "$ids" != "$(ids_of "$out/lane.out" "$(( (bk == 2 ? 2 : 1) * 100 + i))")" ] && k=$((k + 1))
    [ "$(done_of "$out/lane.out" "$((a * 100 + i))" "$key")" = "$word" ] || bad_word=$((bad_word + 1))
    if [ "$bk" != 0 ]; then
      ban=${first_s[$i]}; [ "$bk" = 2 ] && ban=${first_g[$i]}
      [[ " $ids " == *" $ban "* ]] && banned=$((banned + 1))
    fi
  done
  if [ "$k" -ge 1 ] && [ "$bad_word" = 0 ] && [ "$banned" = 0 ]; then
    echo "PASS stage=$name changed=$k/$np shape=$word"
  else
    echo "FAIL stage=$name changed=$k/$np word_mismatches=$bad_word banned_token_seen=$banned (want changed >= 1 and word '$word' under key $key on every done line)"; rc=1
  fi
}
stage bias 4 shape bias 1
stage dry 5 shape dry 0
stage sigma 6 shape sigma 0
stage typical 7 shape typical 0
stage xtc 8 shape xtc 0
stage dyn 9 shape dyn 0
stage dola 10 dola "${DOLA_LAYER:-24}" 0
stage bias-greedy 11 shape bias 2
stage dola-layer8 13 dola "${DOLA_LAYER2:-8}" 0
k=0; eq0=0
for i in $(seq 1 "$np"); do
  [ "$(ids_of "$out/lane.out" "$((10 * 100 + i))")" != "$(ids_of "$out/lane.out" "$((13 * 100 + i))")" ] && k=$((k + 1))
  [ "$(ids_of "$out/lane.out" "$((12 * 100 + i))")" = "$(ids_of "$out/lane.out" "$((2 * 100 + i))")" ] && eq0=$((eq0 + 1))
done
if [ "$k" -ge 1 ]; then echo "PASS dola-layer-read: layers ${DOLA_LAYER:-24} and ${DOLA_LAYER2:-8} differ on $k/$np prompts"; else echo "FAIL dola-layer-read: layers ${DOLA_LAYER:-24} and ${DOLA_LAYER2:-8} give the same output on every prompt"; rc=1; fi
if [ "$eq0" -ge $(( np - 1 )) ]; then echo "PASS dola-alpha0: greedy ids equal gctrl on $eq0/$np prompts (bar np-1)"; else echo "FAIL dola-alpha0: greedy ids equal gctrl on $eq0/$np prompts (bar np-1)"; rc=1; fi
inert=0
for i in $(seq 1 "$np"); do
  for pair in "1 1" "2 2" "3 1"; do
    set -- $pair
    la=$(ids_of "$out/lane.out" "$(( $1 * 100 + i ))"); ba=$(ids_of "$out/base.out" "$(( $2 * 100 + i ))")
    lp=$(done_of "$out/lane.out" "$(( $1 * 100 + i ))" path); bp=$(done_of "$out/base.out" "$(( $2 * 100 + i ))" path)
    if [ "$la" = "$ba" ] && [ "$lp" = "$bp" ] && [ -n "$lp" ]; then inert=$((inert + 1)); fi
    if [ -n "$(done_of "$out/lane.out" "$(( $1 * 100 + i ))" shape)" ]; then echo "FAIL inert: shape word on an unarmed request (arm $1 prompt $i)"; rc=1; fi
  done
done
if [ "$inert" = "$(( np * 3 ))" ]; then echo "PASS inert: $np/$np ids and path equal to base 652dcfd (ctrl, greedy and every-field-off arms, $inert/$(( np * 3 )) request pairs)"; else echo "FAIL inert: $inert/$(( np * 3 )) ids and path equal to base"; rc=1; fi
exit $rc
