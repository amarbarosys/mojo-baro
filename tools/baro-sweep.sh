#!/usr/bin/env bash
# Which GGUFs under a directory have a route. CPU only. usage: tools/baro-sweep.sh [DIR] [OUT]
# One row per file (arch, route, bytes), then one coverage run per dense-candidate arch on its smallest file.
# Route: engine = serve/engine.mojo shape flags, spark = gen-profile recipe, q4x, or none. OUT/table.tsv, OUT/arch.tsv.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:-$HOME/Models}; out=${2:-.work/sweep}; mkdir -p "$out"
[ -x .work/gen-profile ] || ./.venv/bin/mojo build tools/gen-profile.mojo -I tools -o .work/gen-profile > "$out/gp.log" 2>&1 || { echo "FAIL build: gen-profile"; exit 1; }
route() { case $1 in qwen35|qwen35moe) echo engine;; qwen4exp) echo q4x;; *) echo spark;; esac; }
: > "$out/table.tsv"
while IFS= read -r f; do
  a=$(gguf-kv "$f" 2>/dev/null | sed -n "s/^general.architecture *'\(.*\)'\$/\1/p" || true)
  [ -n "$a" ] || a=unreadable
  [ "$a" = clip ] && continue
  printf '%s\t%s\t%s\t%s\n' "$a" "$(route "$a")" "$(stat -Lc %s "$f")" "$f" >> "$out/table.tsv"
done < <(find "$dir" -maxdepth 3 -name '*.gguf' ! -iname '*mmproj*' ! -name 'ggml-vocab*' ! -iname '*imatrix*' -xtype f | sort)
[ -s "$out/table.tsv" ] || { echo "FAIL input: no gguf under $dir"; exit 1; }
: > "$out/arch.tsv"
sort -t$'\t' -k1,1 -k3,3n "$out/table.tsv" | awk -F'\t' '!s[$1]++' > "$out/smallest.tsv"
while IFS=$'\t' read -r a r b f; do
  n=$(awk -F'\t' -v a="$a" '$1 == a' "$out/table.tsv" | wc -l); v=ok; d=$out/$a; mkdir -p "$d"
  if [ "$r" = spark ]; then
    printf 'Hi' > "$d/one.txt"
    if ! HIP_VISIBLE_DEVICES= timeout "${SWEEP_TIMEOUT:-120}" ~/Projects/imports/llama.cpp/build/bin/llama-eval-callback -m "$f" -ngl 0 -c 512 -n 1 --temp 0 -f "$d/one.txt" > "$d/evalcb.log" 2>&1; then v="FAIL evalcb"
    elif ! .work/gen-profile "$f" "$d/profile.mojo" --tmax 16384 --recipe "$d/evalcb.log" > "$d/recipe.log" 2>&1; then v=$(grep -E 'FAIL coverage|unknown architecture|Error' "$d/recipe.log" | head -6 | cut -c1-90 | paste -sd';' || true); [ -n "$v" ] || v="FAIL recipe"; fi
  fi
  printf '%s\t%s\t%s\t%s\n' "$a" "$r" "$n" "$v" | tee -a "$out/arch.tsv"
done < "$out/smallest.tsv"
echo "PASS baro-sweep: $(wc -l < "$out/table.tsv") files, $(wc -l < "$out/arch.tsv") archs, $(grep -c $'\tok$' "$out/arch.tsv" || true) with a route"
