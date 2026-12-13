#!/usr/bin/env bash
# usage: bench/feat/sample/cost.sh CHECK_OUTDIR   (CPU, reads the lane.out of bench/feat/sample/check.sh)
# Cost per generated token of each armed stage = median over prompts of (decode_s armed - decode_s control) / (n - 1),
# in ms. check.sh sends, per prompt, the control and every armed arm back to back in one engine process, so a pair
# shares clocks and cache state. Sampled arms compare to ctrl (arm 1), greedy arms to gctrl (arm 2). Predictions are
# frozen in bench/feat/sample/prereg.md; this prints the measurement next to them, never a verdict.
set -euo pipefail
out=$(realpath "${1:?usage: cost.sh CHECK_OUTDIR}")
f="$out/lane.out"
[ -s "$f" ] || { echo "FAIL cost: no $f"; exit 1; }
rows=$(grep '"done": *true' "$f" | sed -n 's/^{"id":\([0-9]*\),"done":true,"n":\([0-9]*\),.*"decode_s":\([0-9.eE+-]*\),.*/\1 \2 \3/p')
[ -n "$rows" ] || { echo "FAIL cost: no done lines in $f"; exit 1; }
names=(x ctrl gctrl off bias dry sigma typical xtc dyn dola-sampled bias-greedy dola-alpha0-greedy dola-layer8)
echo "$rows" | awk -v names="${names[*]}" '
BEGIN { split(names, nm, " ") }
{ id = $1; n = $2; dur = $3; arm = int(id / 100); p = id % 100; ms[arm, p] = 1000 * dur / (n > 1 ? n - 1 : 1); if (p > np) np = p }
function med(a, k,   i, j, t, v) { for (i = 1; i <= k; i++) v[i] = a[i]; for (i = 2; i <= k; i++) { t = v[i]; j = i - 1; while (j > 0 && v[j] > t) { v[j + 1] = v[j]; j-- } v[j + 1] = t } return (k % 2) ? v[(k + 1) / 2] : (v[k / 2] + v[k / 2 + 1]) / 2 }
END {
  for (arm = 1; arm <= 13; arm++) {
    base = (arm == 2 || arm == 11 || arm == 12) ? 2 : 1
    k = 0; kc = 0
    for (p = 1; p <= np; p++) if ((arm, p) in ms) { d[++k] = ms[arm, p] - ms[base, p]; c[++kc] = ms[base, p] }
    if (k == 0) continue
    printf "COST %-18s %+8.3f ms/token over %-5s (control median %.3f ms/token, %d prompts)\n", nm[arm + 1], med(d, k), (base == 1 ? "ctrl" : "gctrl"), med(c, kc), k
  }
}'
