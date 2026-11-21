#!/usr/bin/env bash
# tokv3-sweep: one tokenizer candidate = (pre-tokenizer, wiki share, sample size, dedupe) -> sample, ONE training for every
# vocabulary size (a smaller BPE vocabulary is a merge prefix of the larger), score on every held-out tail. CPU only.
#   tokv3-sweep.sh C_DIR OUT_DIR NAME PRE WIKI_SHARE MB [dedup | nodedup | tpl]   (tpl: dedupe prose and code, keep the
#   repeated lines of the row-template sources mm, gsmt, tools)
#   C_DIR = tokv3-corpus.sh output; PRE = qwen2 | llama3 | gpt2 | refact | dscoder (each is a llama.cpp pre-type, regex copied
#   from src/llama-vocab.cpp); sample = wiki WIKI_SHARE x MB, the rest over the other sources by min(usable bytes, 60 MB).
# Writes OUT/NAME/{prep.log, train.log, tok{V}.json, score.tsv "NAME V source bytes ids"}; the sample is deleted unless KEEP=1.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
C=${1:?C_DIR}; O=${2:?OUT_DIR}; N=${3:?NAME}; PRE=${4:?PRE}; WS=${5:?WIKI_SHARE}; MB=${6:?MB}; DD=${7:-dedup}
Q=${BPEQ:-$R/.work/tokv3/bpeq}; BASE=${BASE_TOK:-$HOME/Models/qwen3-8b/tokenizer.json}; VS=${VS:-8192,12288,16384,24576}; HOLD=${HOLD:-2000000}
[ -x "$Q" ] && [ -s "$BASE" ] && [ -s "$C/inventory.tsv" ] || fail input "need $Q, $BASE, $C/inventory.tsv"
mkdir -p "$O/tpl" "$O/$N"; T=$O/tpl/$PRE.json
QW="(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
split() { jq -n --arg r "$1" '{type: "Split", pattern: {Regex: $r}, behavior: "Isolated", invert: false}'; }
bl() { jq -n --argjson u "$1" '{type: "ByteLevel", add_prefix_space: false, trim_offsets: false, use_regex: $u}'; }
case "$PRE" in  # normalizer null: llama.cpp and bpeq never normalize, so the file says what is served
  qwen2) seq="[$(split "$QW"),$(bl false)]" ;;
  llama3) seq="[$(split "${QW/|\\p\{N\}|/|\\p\{N\}\{1,3\}|}"),$(bl false)]" ;;
  gpt2) seq="[$(bl true)]" ;;
  refact) seq="[$(split '\p{N}'),$(bl true)]" ;;
  dscoder) seq="[$(split '[\r\n]'),$(split '\s?\p{L}+'),$(split '\s?\p{P}+'),$(split '[一-龥ࠀ-一가-퟿]+'),$(split '\p{N}'),$(bl false)]" ;;
  *) fail pre "$PRE: qwen2 | llama3 | gpt2 | refact | dscoder" ;;
esac
jq -c --argjson s "$seq" '.normalizer = null | .pre_tokenizer = {type: "Sequence", pretokenizers: $s}' "$BASE" > "$T.$$" && mv "$T.$$" "$T"
specs=$(awk -F'\t' -v ws="$WS" -v mb="$MB" -v h="$HOLD" -v c="$C" -v dd="$DD" 'NR > 1 && $2 > 0 {u[$1] = $2 - h; if ($1 != "wiki") {w[$1] = (u[$1] < 6e7 ? u[$1] : 6e7); tot += w[$1]}}
  END {printf "%s/src/wiki.txt:%d", c, ws * mb * 1e6; for (p in w) printf " %s/src/%s.txt:%d%s", c, p, (1 - ws) * mb * 1e6 * w[p] / tot, (dd == "tpl" && p ~ /^(mm|gsmt|tools)$/ ? ":dup" : ""); print ""}' "$C/inventory.tsv")
# shellcheck disable=SC2086
env $([ "$DD" = nodedup ] && echo BPEQ_NODEDUP=1 || echo BPEQ_DD=1) "$Q" prep "$O/$N/sample.txt" "$HOLD" $specs > "$O/$N/prep.log" || fail prep "$N"
X2=()  # X2T=T: bpeq stage 2 from T ids on, pieces cut by the llama.cpp superbpe split (digit groups only)
if [ -n "${X2T:-}" ]; then
  jq -c --argjson s "[$(split '\p{N}+'),$(split '(?=(\d{3})+(?!\d))'),$(bl false)]" '.normalizer = null | .pre_tokenizer = {type: "Sequence", pretokenizers: $s}' \
    "$BASE" > "$O/tpl/superbpe.json"
  X2=("$O/tpl/superbpe.json" "$X2T")
fi
"$Q" train "$T" "$O/$N/sample.txt" "$VS" "$O/$N/tok{V}.json" "${X2[@]}" > "$O/$N/train.log" || fail train "$N (see $O/$N/train.log)"
[ "${KEEP:-0}" = 1 ] || rm -f "$O/$N/sample.txt"
: > "$O/$N/score.tsv"
for V in ${VS//,/ }; do
  "$Q" count "$O/$N/tok$V.json" "$C"/hold/*.txt | awk -v n="$N" -v v="$V" '{s = $1; sub(/.*\//, "", s); sub(/\.txt$/, "", s); print n "\t" v "\t" s "\t" $2 "\t" $3}' >> "$O/$N/score.tsv" || fail count "$N $V"
done
echo "DONE $N $(tail -1 "$O/$N/prep.log")"
