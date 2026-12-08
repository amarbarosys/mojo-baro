#!/usr/bin/env bash
# metis-mix: the METIS_COMPACT=1 prototype mix. Text parts (wiki 60 MB, Brain md 59 MB, transcripts 19.6 MB) as in the first
# prototype (.work/proto/parts); MetaMath (first 40 MB, cut at an example end) and GSM8K-tool regenerated with the compact
# system turn; toolgen train rows (real brain_ask / web_fetch / run_js calls) x REP. Held-out rows never enter.
# Every part is split at line ends into ~1 MB chunks, chunks shuffled with a fixed seed, concatenated, bpeq-encoded, and the
# ids decoded back and compared byte for byte.
#   metis-mix.sh OUT_DIR [REP]    (REP 4)
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
O=${1:?OUT_DIR}; REP=${2:-4}; W=$R/.work
mkdir -p "$O/parts" "$O/chunks"; rm -f "$O/chunks/"*
for p in wiki brain tx; do ln -sf "$W/proto/parts/$p.txt" "$O/parts/$p.txt"; done
for f in "$W/cotc/metamath.txt" "$W/cotc/gsmtool_train.txt" "$W/cotfmt" "$W/bpeq"; do [ -e "$f" ] || fail input "$f missing"; done
head -c 40000000 "$W/cotc/metamath.txt" | awk 'BEGIN{RS="<\\|endoftext\\|>\n"; ORS=""} {if (RT != "") print $0 RT}' > "$O/parts/mm.txt"
cp "$W/cotc/gsmtool_train.txt" "$O/parts/gsmt.txt"
cat "$W/tooldata/js.train.jsonl" "$W/tooldata/brain.train.jsonl" "$W/tooldata/web.train.jsonl" > "$O/tools.jsonl"
for _ in $(seq "$REP"); do cat "$O/tools.jsonl"; done | shuf --random-source=<(yes) > "$O/tools.rep.jsonl"
METIS_COMPACT=1 "$W/cotfmt" toolj "$O/tools.rep.jsonl" "$O/parts/tools.txt" || fail cotfmt toolj
for p in wiki brain tx mm gsmt tools; do split -C 1000000 -d -a 4 "$O/parts/$p.txt" "$O/chunks/${p}_"; done
ls "$O/chunks" | shuf --random-source=<(yes) | sed "s|^|$O/chunks/|" | xargs cat > "$O/mix.txt"
"$W/bpeq" encode "$W/tokq/tokenizer.json" "$O/mix.txt" "$O/mix.u16" || fail encode bpeq
"$W/bpeq" decode "$W/tokq/tokenizer.json" "$O/mix.u16" "$O/mix.rt.txt" || fail decode bpeq
cmp -s "$O/mix.txt" "$O/mix.rt.txt" || fail roundtrip "decode(encode(mix)) differs from mix.txt"
rm -f "$O/mix.rt.txt"
for p in wiki brain tx mm gsmt tools; do printf '%s %s B, ' "$p" "$(stat -L -c %s "$O/parts/$p.txt")"; done
echo "chunks $(ls "$O/chunks" | wc -l), mix $(stat -c %s "$O/mix.txt") B, ids $(( $(stat -c %s "$O/mix.u16") / 2 ))"
