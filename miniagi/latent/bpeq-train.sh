#!/usr/bin/env bash
# bpeq-train: own 8k byte-level BPE for Metis, trained on our data, with its gate.
#   bpeq-train.sh OUT_DIR [WIKI_SHARE 0.7] [MB 60]
# Sample: MB of text from .work/proto2/parts (wiki at WIKI_SHARE, the other parts by size), minus each part's last 2 MB,
# which are held out. Writes OUT/tokenizer.json (bpeq layout: bytes 0..255, learned tokens, 9 specials at 8167, reserved),
# OUT/q.vocab (trainer vocab). Gate on every held-out tail: bpeq encode == HF tokenizers (oracle, line by line as bpeq
# encodes), bpeq decode == text byte for byte; prints bytes/id per part against the current bpeq (.work/tokq).
# Still needed before a run uses it: llama.cpp parity after export (metis-template-gate.sh on the exported GGUF).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$(dirname "$0")/../.."
O=${1:?OUT_DIR}; WS=${2:-0.7}; MB=${3:-60}; P=.work/proto2/parts; HOLD=2000000; SRC=.work/tokq/tokenizer.json; Q=.work/bpeq
PY=./.venv/bin/python
[ -x "$Q" ] && [ -s "$SRC" ] && [ -d "$P" ] || fail input "need $Q, $SRC, $P"
mkdir -p "$O"; : > "$O/sample.txt"
parts="wiki brain tx mm gsmt tools"
other=0; for p in $parts; do [ $p = wiki ] || other=$((other + $(stat -L -c %s $P/$p.txt))); done
for p in $parts; do
  sz=$(stat -L -c %s $P/$p.txt)
  n=$(awk -v ws="$WS" -v mb="$MB" -v sz="$sz" -v o="$other" -v w=$([ $p = wiki ] && echo 1 || echo 0) \
      'BEGIN{n = w ? ws*mb*1e6 : (1-ws)*mb*1e6*sz/o; printf "%d", n}')
  [ "$n" -lt $((sz - HOLD)) ] || n=$((sz - HOLD))
  head -c "$n" $P/$p.txt | sed '$d' >> "$O/sample.txt"
  tail -c $HOLD $P/$p.txt | tail -n +2 > "$O/hold-$p.txt"
done
"$Q" train "$SRC" "$O/sample.txt" 8192 "$O/tokenizer.json" | tee "$O/train.log" || fail train "see $O/train.log"
"$Q" vocab "$O/tokenizer.json" "$O/q.vocab" || fail vocab "$O/q.vocab"
bad=0
for p in $parts; do
  h="$O/hold-$p.txt"
  "$Q" encode "$O/tokenizer.json" "$h" "$O/$p.u16" > "$O/$p.enc" || fail encode "$p"
  "$Q" decode "$O/tokenizer.json" "$O/$p.u16" "$O/$p.rt" || fail decode "$p"
  cmp -s "$h" "$O/$p.rt" || { echo "FAIL round trip $p"; bad=1; }
  "$PY" -c '
import sys, array
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1]); ids = array.array("H")
pieces = open(sys.argv[2], encoding="utf-8").read().split("\n")
for k, s in enumerate(pieces):
    s = s + ("\n" if k + 1 < len(pieces) else "")
    if s: ids.extend(t.encode(s, add_special_tokens=False).ids)
open(sys.argv[3], "wb").write(ids.tobytes())' "$O/tokenizer.json" "$h" "$O/$p.hf.u16" || fail oracle "$p"
  cmp -s "$O/$p.u16" "$O/$p.hf.u16" || { echo "FAIL hf parity $p"; bad=1; }
  "$Q" encode "$SRC" "$h" "$O/$p.old.u16" > /dev/null || fail encode-old "$p"
  b=$(stat -c %s "$h"); nn=$(( $(stat -c %s "$O/$p.u16") / 2 )); no=$(( $(stat -c %s "$O/$p.old.u16") / 2 ))
  awk -v p=$p -v b=$b -v nn=$nn -v no=$no 'BEGIN{printf "%-6s ids %8d (bpeq %8d)  bytes/id %.3f (bpeq %.3f)  %+.1f%%\n", p, nn, no, b/nn, b/no, 100*(no/nn-1)}'
done | tee "$O/gate.txt"
grep -q FAIL "$O/gate.txt" && bad=1
[ $bad = 0 ] && echo "PASS bpeq-train gate: hf parity + round trip on 6 held-out parts" || fail gate "see $O/gate.txt"
