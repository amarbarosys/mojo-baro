#!/usr/bin/env bash
# tokv3-train: the Metis tokenizer v3, from the text sources to a gated tokenizer directory. CPU only, about 6 minutes.
#   tokv3-train.sh OUT_DIR [V 16384]
# Recipe (measured, docs/lanes/2026-11-20-tokv3-report.md): byte-level BPE, Qwen pre-tokenizer (llama.cpp pre-type qwen2,
# single digits), no normalizer, 600 MB sample at 70% wiki with the other sources by min(size, 60 MB), prose and code
# deduped by line, row-template sources (mm, gsmt, tools) kept whole, NFC-unsafe lines dropped, last 2 MB of every source
# held out. Ids: 0..255 bytes, learned tokens in merge order, 9 specials at V - 25, 16 reserved to V - 1 (bpeq layout).
# Writes OUT/tokenizer.json, OUT/q.vocab (trainer vocab), OUT/c (sources, held-out tails, inventory), OUT/gate/gate.txt.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
O=${1:?OUT_DIR}; V=${2:-16384}; L=${MOJO_LIBS:-$HOME/Projects/mojo/mojo-libs/libs}; Q=$R/.work/tokv3/bpeq
mkdir -p "$O" "$R/.work/tokv3"; O=$(realpath "$O")
if [ ! -x "$Q" ] || [ "$H/bpeq.mojo" -nt "$Q" ] || [ "$H/nfc_table.mojo" -nt "$Q" ]; then  # a tool binary is never older than its source
  rm -f "$Q"; (cd "$R" && ./.venv/bin/mojo build miniagi/latent/bpeq.mojo -I "$L/tokenizers/src" -I "$L/json/src" -I "$L/uregex/src" \
    -I miniagi/latent -o "$Q") > "$O/bpeq-build.log" 2>&1 || fail build "bpeq (see $O/bpeq-build.log)"
fi
[ -s "$O/c/inventory.tsv" ] || "$H/tokv3-corpus.sh" "$O/c" > "$O/corpus.log" || fail corpus "see $O/corpus.log"
BPEQ=$Q VS=$V "$H/tokv3-sweep.sh" "$O/c" "$O/sw" final qwen2 0.70 600 tpl || fail sweep final
cp "$O/sw/final/tok$V.json" "$O/tokenizer.json"
"$Q" vocab "$O/tokenizer.json" "$O/q.vocab" || fail vocab "$O/q.vocab"
cat "$O/sw/final/prep.log" "$O/sw/final/train.log"
awk -F'\t' '{printf "%-7s bytes/id %.3f\n", $3, $4 / $5}' "$O/sw/final/score.tsv"
BPEQ=$Q "$H/tokv3-gate.sh" "$O" "$O/c"
