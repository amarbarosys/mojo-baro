#!/usr/bin/env bash
# usage: bench/ailab/parity.sh REF_DIR CAND_DIR
# Greedy identity per state: every response in CAND_DIR (load.sh output) carries the same generated token ids
# (choices[0].tokens) as the REF_DIR response for the same state. REF_DIR must hold one response per state
# (load.sh N=1 over 20 rounds); CAND_DIR may hold several per state (all must match).
# Prints one line per state and "parity: E/T equal, S states"; exit 0 all equal, 1 any mismatch or missing.
set -euo pipefail
[ $# -eq 2 ] || { echo "FAIL usage: parity.sh REF_DIR CAND_DIR"; exit 1; }
ref=$1; cand=$2
declare -A want
while IFS=$'\t' read -r r b s code _; do
  [ "$code" = 200 ] || continue
  want[$s]=$(jq -c '.choices[0].tokens' "$ref/r$r-b$b.json")
done < "$ref/lat.tsv"
[ "${#want[@]}" -eq 20 ] || { echo "FAIL ref: ${#want[@]} of 20 states in $ref"; exit 1; }
eq=0; tot=0; bad=0
declare -A seen
while IFS=$'\t' read -r r b s code _; do
  tot=$((tot + 1))
  got=$(jq -c '.choices[0].tokens' "$cand/r$r-b$b.json" 2>/dev/null || echo null)
  if [ "$code" = 200 ] && [ "$got" = "${want[$s]}" ]; then eq=$((eq + 1)); seen[$s]=1
  else bad=$((bad + 1)); echo "DIFF state s$(printf %02d "$s") r$r b$b http=$code ref_n=$(jq length <<<"${want[$s]}") got_n=$(jq 'length' <<<"$got" 2>/dev/null || echo -)"; fi
done < "$cand/lat.tsv"
echo "parity: $eq/$tot equal, ${#seen[@]} states covered"
[ "$bad" -eq 0 ] && [ "$tot" -gt 0 ] || { echo "FAIL parity: $bad of $tot differ ($cand vs $ref)"; exit 1; }
