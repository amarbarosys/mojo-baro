#!/usr/bin/env bash
# tok4: Metis tokenizer v4 candidates, CPU only. Stage A of docs/plans/2026-11-23-metis-tok4-prereg.md.
#   tok4.sh OUT_DIR     corpus (tokv3-corpus.sh) + app source (Baro app tool rows, last 400 kB held out), then one
#                       tokv3-sweep arm per candidate at V 8192, scored as bytes per id on every held-out tail and as
#                       ids per assistant tool call on the held-out app rows. Table: OUT/table.tsv
# Arms: x4 (X2T 4096, no app rows = x4096 recipe, control), x6 (X2T 6144), x4a (x4 + app rows), x6a (x6 + app rows).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
O=$(realpath -m "${1:?OUT_DIR}"); C=$O/c; Q=$R/.work/tokv3/bpeq; AH=400000
mkdir -p "$O"
[ -x "$Q" ] || cp "$R/.work/bpeq" "$Q" 2> /dev/null || fail bpeq "build it with tokv3-train.sh"
[ -s "$C/inventory.tsv" ] || "$H/tokv3-corpus.sh" "$C" > "$O/corpus.log" || fail corpus "see $O/corpus.log"
CA=$O/ca  # corpus + app source: links to c, app text split train / held-out at a line start
if [ ! -s "$CA/inventory.tsv" ]; then
  mkdir -p "$CA/src" "$CA/hold"; ln -sf "$C"/src/* "$CA/src/"; ln -sf "$C"/hold/* "$CA/hold/"
  jq -j .text "$R/.work/sleep/approws/app.u16.rows" > "$O/app.txt"
  n=$(stat -c %s "$O/app.txt"); cut=$(head -c $((n - AH)) "$O/app.txt" | wc -l)
  head -n "$cut" "$O/app.txt" > "$CA/src/app.txt"; tail -n +$((cut + 1)) "$O/app.txt" > "$CA/hold/app.txt"
  { cat "$C/inventory.tsv"; printf 'app\t%s\t%s\t%s\t.work/sleep/approws/app.u16.rows\t%s\n' "$(stat -c %s "$O/app.txt")" \
      "$(wc -l < "$O/app.txt")" "$(stat -c %s "$CA/hold/app.txt")" "$(sha256sum "$O/app.txt" | cut -c1-16)"; } > "$CA/inventory.tsv"
  ln -sf "$CA/hold/app.txt" "$C/hold/app.txt"  # every arm is scored on the app tail
fi
arm() {  # NAME C_DIR X2T
  [ -s "$O/sw/$1/score.tsv" ] || BPEQ=$Q VS=8192 X2T=$3 "$H/tokv3-sweep.sh" "$2" "$O/sw" "$1" qwen2 0.70 600 tpl > /dev/null || fail arm "$1"
}
arm x4 "$C" 4096 & arm x6 "$C" 6144 & arm x4a "$CA" 4096 & arm x6a "$CA" 6144 & wait
# ids per tool call: every <tool_call>...</tool_call> span of the held-out app text, one per line
tr '\n' ' ' < "$CA/hold/app.txt" | grep -o '<tool_call>[^<]*</tool_call>' > "$O/calls.txt" || true
nc=$(wc -l < "$O/calls.txt"); [ "$nc" -gt 0 ] || fail calls "no tool calls in the app tail"
{ printf 'arm\tsource\tbytes_per_id\n'
  for a in x4 x6 x4a x6a; do
    [ -s "$O/sw/$a/score.tsv" ] || fail score "$a"
    awk -F'\t' '{printf "%s\t%s\t%.4f\n", $1, $3, $4 / $5}' "$O/sw/$a/score.tsv"
    "$Q" count "$O/sw/$a/tok8192.json" "$O/calls.txt" | awk -v a="$a" -v n="$nc" '{printf "%s\tids_per_call\t%.2f\n", a, $3 / n}'
  done; } > "$O/table.tsv"
cat "$O/table.tsv"
