#!/usr/bin/env bash
# tokv3-corpus: every text source for the Metis tokenizer v3, one file (or link) per source, its held-out tail, an inventory.
#   tokv3-corpus.sh OUT_DIR        writes OUT/src/NAME.txt, OUT/hold/NAME.txt, OUT/inventory.tsv (name, bytes, lines, origin)
# Sources (SRC_WORK = the checkout's .work that holds the corpora, default this tree's):
#   wiki   corpus/wiki6g.txt (enwiki prose)        brain  proto/parts/brain.txt (Brain md, redacted)
#   tx     proto/parts/tx.txt (transcripts)        mm     cotc/metamath.txt (MetaMathQA, all of it)
#   gsmt   cotc/gsmtool_train.txt (GSM8K tool)     tools  tooldata/{js,brain,web,calc}.train.jsonl through cotfmt toolj, each
#   code   tracked mojo/sh/md/py/rs/toml/fish files (< 400 kB) of our git repos under ~/Projects/mojo and ~/iTools,   row once
#          in md5-of-path order (vendored trees left out)   papers ~/PaperBrain/papers/*.md
# Held-out = the last HOLD (2 MB) bytes of a source from its first line start; `bpeq prep` never reads them. tools is 2 MB in
# all, so its held-out is the generator's own held-out subjects (tooldata/*.heldout.jsonl), which no train row shares.
# Score-only sources (never in a sample): bench (LAMBADA, ARC, PIQA eval text), graphs (edge lists, digits only).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
O=${1:?OUT_DIR}; W=${SRC_WORK:-$R/.work}; HOLD=${HOLD:-2000000}; CF=${COTFMT:-$R/.work/cotfmt}; D=$HOME/Models/datasets
[ -x "$CF" ] || fail build "$CF missing (mojo build miniagi/latent/cotfmt.mojo -I . -I miniagi/latent -o .work/cotfmt)"
mkdir -p "$O/src" "$O/hold"
lnk() { [ -s "$2" ] || fail input "$2 missing"; ln -sfn "$(realpath "$2")" "$O/src/$1.txt"; echo "$1	$2" >> "$O/origin.tsv"; }
: > "$O/origin.tsv"
lnk wiki "$W/corpus/wiki6g.txt"; lnk brain "$W/proto/parts/brain.txt"; lnk tx "$W/proto/parts/tx.txt"
lnk mm "$W/cotc/metamath.txt"; lnk gsmt "$W/cotc/gsmtool_train.txt"
for s in train heldout; do
  cat "$W"/tooldata/{js,brain,web,calc}.$s.jsonl > "$O/tools.$s.jsonl"
  METIS_COMPACT=1 "$CF" toolj "$O/tools.$s.jsonl" "$O/tools.$s.txt" > /dev/null || fail cotfmt "toolj $s"
done
mv "$O/tools.train.txt" "$O/src/tools.txt"; echo "tools	$W/tooldata/*.train.jsonl (cotfmt toolj)" >> "$O/origin.tsv"
for r in "$HOME"/Projects/mojo/*/ "$HOME/iTools/"; do
  case "$(basename "$r")" in modular*|llama*|*-ref|imports|*-public|*-archive|*-lanes) continue ;; esac
  [ -d "$r/.git" ] || continue
  git -C "$r" ls-files -- '*.mojo' '*.sh' '*.md' '*.py' '*.rs' '*.toml' '*.fish' | sed "s|^|$r|"
done | while IFS= read -r f; do
  [ -f "$f" ] && [ "$(stat -c %s "$f")" -lt 400000 ] && echo "$(printf '%s' "${f#"$HOME"/}" | md5sum | cut -c1-32) $f" || true
done | sort | cut -d' ' -f2- > "$O/code.files"
while IFS= read -r f; do cat "$f"; echo; done < "$O/code.files" > "$O/src/code.txt"
echo "code	$(wc -l < "$O/code.files") tracked files of our repos (list: code.files)" >> "$O/origin.tsv"
cat "$HOME"/PaperBrain/papers/*.md > "$O/src/papers.txt"; echo "papers	~/PaperBrain/papers/*.md" >> "$O/origin.tsv"
# score-only text
jq -r '.text // .question // .goal // empty' "$D"/bench/lambada_test.jsonl "$D"/bench/arc-easy_test.jsonl "$D"/bench/arc-challenge_test.jsonl \
  "$D"/bench/piqa_valid.jsonl > "$O/hold/bench.txt" || fail bench "jq on $D/bench"
[ -s "$O/hold/bench.txt" ] || fail bench "no text read from $D/bench"
tail -c "$HOLD" "$D/graphs/roadNet-CA.edges" | tail -n +2 > "$O/hold/graphs.txt"
cp "$O/tools.heldout.txt" "$O/hold/tools.txt"
printf 'name\tbytes\tlines\thold_bytes\torigin\n' > "$O/inventory.tsv"
for p in wiki brain tx mm gsmt tools code papers; do
  f="$O/src/$p.txt"; sz=$(stat -L -c %s "$f")
  if [ "$p" != tools ]; then
    [ "$sz" -gt $((2 * HOLD)) ] || fail size "$p is $sz bytes, not above twice the held-out tail"
    tail -c "$HOLD" "$f" | tail -n +2 > "$O/hold/$p.txt"
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$p" "$sz" "$(wc -l < "$f")" "$(stat -c %s "$O/hold/$p.txt")" "$(awk -F'\t' -v p="$p" '$1 == p {print $2}' "$O/origin.tsv")"
done >> "$O/inventory.tsv"
for p in bench graphs; do printf '%s\t%s\t%s\t%s\t%s\n' "$p" 0 0 "$(stat -c %s "$O/hold/$p.txt")" "score only"; done >> "$O/inventory.tsv"
column -t -s'	' "$O/inventory.tsv"
