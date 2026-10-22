#!/usr/bin/env bash
# Judge MEGA2 job 2 (exchange/mega2-report.md "Preregistration: job 2") from the arm dirs written by
# .work/mega2/j2/j2a.sh and j2b.sh: S1 (BARO_SEQS=1 control) and P1..P3 (BARO_SEQS=2), each a
# bench/vero-ab.sh output (wall.txt, req.tsv, arm.txt, server.log), plus the ident-*.txt files.
#   bench/mega2-replay-judge.sh J2DIR        -> the J2.1-J2.7 table, exit 1 on a hard miss (J2.1, J2.6)
set -uo pipefail
j=${1:?usage: mega2-replay-judge.sh J2DIR}
st=0
wall() { awk '/^wall_s/ { print $2 }' "$j/$1/wall.txt" 2>/dev/null; }
cached() { awk -F'\t' 'NR > 1 { c += $5 } END { print c + 0 }' "$j/$1/req.tsv" 2>/dev/null; }
s1=$(wall S1)
echo "S1 wall ${s1:-missing} s (J2.3 band 180-215, amended for warm-tools); cached sum $(cached S1); load $(grep -h 'load at' "$j/S1/arm.txt" | tr '\n' ';')"
for p in P1 P2 P3; do
	[[ -f $j/$p/wall.txt ]] || { echo "$p: not run"; continue; }
	w=$(wall $p)
	r=$(awk -v a="$w" -v b="$s1" 'BEGIN { if (b > 0) printf "%.3f", a / b; else print "nan" }')
	i1=$(cat "$j/ident-$p-S1.txt" 2>/dev/null); i2=$(cat "$j/ident-$p-F1.txt" 2>/dev/null)
	echo "$p wall $w s, P/S1 = $r (J2.4 prediction 0.74-0.84, bar 0.85); cached sum $(cached $p) (J2.7: >= S1 - 14000)"
	echo "  J2.1 vs S1: ${i1:-missing}"; [[ $i1 == identity:\ 25\ /\ 25* ]] || { echo "  FAIL J2.1 $p"; st=1; }
	echo "  J2.2 vs F1: ${i2:-missing}"
	echo "  load $(grep -h 'load at' "$j/$p/arm.txt" | tr '\n' ';')"
done
echo "J2.2 S1 vs F1: $(cat "$j/ident-S1-F1.txt" 2>/dev/null)"
for a in S1 P1 P2 P3; do
	[[ -f $j/$a/arm.txt ]] || continue
	rb=$(grep -c '^readback ok' "$j/$a/arm.txt"); fw=$(grep -c 'fail word: [1-9]' "$j/$a/server.log"); gtt=$(grep -o 'max gtt [0-9]*' "$j/$a/arm.txt")
	ps=$(grep -c 'persona .* sha256 e2dedbb5c45410cd' "$j/$a/arm.txt")
	echo "J2.6 $a: readbacks $rb, non-zero fail words $fw, $gtt MiB, persona pinned $ps"
	(( fw == 0 && ps == 1 && rb >= 8 )) || { echo "  FAIL J2.6 $a"; st=1; }
done
w=(); for p in P1 P2 P3; do [[ -f $j/$p/wall.txt ]] && w+=("$(wall $p)"); done
(( ${#w[@]} < 2 )) || printf '%s\n' "${w[@]}" | awk '{ if (NR == 1 || $1 < lo) lo = $1; if (NR == 1 || $1 > hi) hi = $1 } END { printf "J2.5 P wall spread %.1f%% (band < 3%%)\n", 100 * (hi - lo) / lo }'
exit $st
