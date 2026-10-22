#!/usr/bin/env bash
# Identity gate for two bench/vero-replay.sh outputs of baro arms: the generated token ids of every
# request (resp/<conv>.<turn>.json, choices[0].tokens) must be equal. Prints the count and the first
# differing requests with the index of the first differing id; exit 0 only when all are equal.
#   bench/vero-ident.sh REF_OUT ARM_OUT
set -euo pipefail
a=${1:?usage: vero-ident.sh REF_OUT ARM_OUT} b=${2:?}
n=0 same=0 bad=()
for f in "$a"/resp/*.json; do
	g=$b/resp/$(basename "$f")
	n=$((n + 1))
	[[ -f $g ]] || { bad+=("$(basename "$f" .json):missing"); continue; }
	d=$(jq -n --slurpfile x "$f" --slurpfile y "$g" '($x[0].choices[0].tokens) as $p | ($y[0].choices[0].tokens) as $q
		| if ($p | length) == 0 then "no-ids" elif $p == $q then "same"
		else ([range(0; [($p|length), ($q|length)] | min) | select($p[.] != $q[.])][0] // ([($p|length), ($q|length)] | min) | tostring) end')
	d=${d//\"/}
	if [[ $d == same ]]; then same=$((same + 1)); else bad+=("$(basename "$f" .json):$d"); fi
done
echo "identity: $same / $n requests with equal generated ids${bad:+; differ (conv.turn:first index) ${bad[*]:0:12}}"
((same == n))
