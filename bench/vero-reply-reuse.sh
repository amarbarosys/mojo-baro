#!/usr/bin/env bash
# How much of a turn's own reply comes back verbatim in the next prompt of the same conversation,
# from an engine wire recorded with wire-tee (WIRE.in = request lines, WIRE.out = engine stdout).
# Today a turn restores at the previous PROMPT's checkpoint and prefills its own reply again; a
# checkpoint at the end of generation would skip the matching part. Per request: the previous request
# of the conversation (longest earlier prompt that is a prefix up to its last 8 ids, checked every 61
# ids and on the 64 before those: the generation prefix, e.g. an empty think block, renders differently
# once the turn is history), the divergence point d, and how many of the previous request's generated
# ids the new prompt repeats from d on.
#   bench/vero-reply-reuse.sh WIRE.in WIRE.out OUT.tsv
# OUT.tsv: id prompt_len prev_id prev_len diverge generated matched; summary on stderr.
set -euo pipefail
export LC_ALL=C
win=${1:?usage: vero-reply-reuse.sh WIRE.in WIRE.out OUT.tsv} wout=${2:?} out=${3:?}
tmp=$(mktemp -d "$(dirname "$out")/.reuse.XXXXXX"); trap 'rm -rf "$tmp"' EXIT
jq -r 'select(.prompt != null) | "P\t\(.id)\t\(.prompt | join(" "))"' "$win" > "$tmp/w"
grep -E '^\{"id":[0-9]+,"tok":' "$wout" | jq -r '"\(.id) \(.tok)"' \
	| awk '{ g[$1] = g[$1] " " $2; if (!($1 in seen)) { seen[$1] = 1; o[++n] = $1 } } END { for (i = 1; i <= n; i++) print "G\t" o[i] "\t" substr(g[o[i]], 2) }' >> "$tmp/w"
awk -F'\t' -v OFS='\t' '
$1 == "P" { n++; id[n] = $2; L[n] = split($3, t, " "); for (i = 1; i <= L[n]; i++) tok[n, i] = t[i]; next }
$1 == "G" { G[$2] = $3; next }
END {
	print "id", "prompt_len", "prev_id", "prev_len", "diverge", "generated", "matched"
	for (r = 1; r <= n; r++) {
		best = 0
		for (p = 1; p < r; p++) {
			if (L[p] >= L[r] || (best && L[p] <= L[best])) continue
			ok = 1
			e = L[p] - 8
			for (i = 1; i <= e && ok; i += 61) if (tok[p, i] != tok[r, i]) ok = 0
			for (i = (e > 64 ? e - 63 : 1); i <= e && ok; i++) if (tok[p, i] != tok[r, i]) ok = 0
			if (ok) best = p
		}
		if (!best) { print id[r], L[r], "-", 0, 0, 0, 0; continue }
		d = L[best] - 8
		while (d < L[best] && tok[best, d + 1] == tok[r, d + 1]) d++
		ng = split(G[id[best]], g, " "); m = 0
		while (m < ng && d + m + 1 <= L[r] && g[m + 1] == tok[r, d + m + 1]) m++
		print id[r], L[r], id[best], L[best], d, ng, m
		sg += ng; sm += m; nr++
	}
	printf "SUMMARY requests_with_prev %d generated %d matched %d (%.1f%%)\n", nr, sg, sm, (sg ? 100 * sm / sg : 0) > "/dev/stderr"
}' "$tmp/w" > "$out"
