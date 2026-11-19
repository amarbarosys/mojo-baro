#!/usr/bin/env bash
# baro-bench.sh PARAMS.f32 OUT: zero-shot likelihood bench (ARC-Easy, ARC-Challenge, PIQA, LAMBADA) of a trained checkpoint,
# with the untrained-init control in the same gpu-wait job (it must land on chance: ARC 0.25, PIQA 0.5, LAMBADA acc 0).
#   BIN=.work/latent63m/z512 TOK=.work/tokq BENCH=~/Models/datasets/bench miniagi/latent/baro-bench.sh .work/ab/s1/params.f32 .work/bench/run1
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
P=${1:?PARAMS.f32}; O=${2:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${BIN:-$R/.work/latent63m/z512}; TOK=${TOK:-$R/.work/tokq}; BENCH=${BENCH:-$HOME/Models/datasets/bench}; S=${S:-512}
NB=${NB:-$(( 16384 / S > 0 ? 16384 / S : 1 ))}  # rows per batch: 16,384 ids as at S=512 b=32 (b=32 at S=4096 asked for 69 GB)
mkdir -p "$O"
[ -x "$R/.work/benchprep" ] || fail build "$R/.work/benchprep missing (mojo build miniagi/latent/benchprep.mojo)"
[ -s "$O/b.req" ] || "$R/.work/benchprep" build "$TOK/tokenizer.json" "$BENCH" "$S" "$O/b.req" || fail prep requests
A="toks 0 $NB 1 - 32 corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=$S score=$O/b.req"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 1800 -- bash -c "$BIN $A sout=$O/rand.scores && $BIN $A init=$P sout=$O/model.scores") > "$O/run.log" 2>&1 || fail score "see $O/run.log"
"$R/.work/benchprep" report "$O/b.req" "$O/rand.scores" > "$O/rand.txt"
"$R/.work/benchprep" report "$O/b.req" "$O/model.scores" > "$O/model.txt"
awk '/arc_easy/{if ($5 < 0.22 || $5 > 0.28) bad=1} /piqa/{if ($5 < 0.47 || $5 > 0.53) bad=1} END{exit bad}' "$O/rand.txt" || fail control "untrained init is off chance: $(cat "$O/rand.txt")"
echo "== control (untrained)"; cat "$O/rand.txt"; echo "== model $P"; cat "$O/model.txt"
# part 2 (GSM=1): GSM8K test greedy generation, plain and with the calc tool loop (chat template + system turn)
if [ "${GSM:-0}" = 1 ]; then
  G=$BENCH/../cot/gsm8k/test.jsonl; [ -s "$G" ] || G=$HOME/Models/datasets/cot/gsm8k/test.jsonl
  "$R/.work/benchprep" gtest "$G" > "$O/gtest.txt" || fail gtest "$(cat "$O/gtest.txt")"
  for t in 0 1; do [ -s "$O/gsm$t.greq" ] || "$R/.work/benchprep" gbuild "$TOK/tokenizer.json" "$G" $t "$O/gsm$t.greq"; done
  GA="toks 0 $NB 1 - 32 corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=$S init=$P gmax=${GMAX:-320}"
  (cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 3600 -- bash -c "$BIN $GA gen=$O/gsm0.greq gout=$O/gsm0.out gtools=0 && $BIN $GA gen=$O/gsm1.greq gout=$O/gsm1.out gtools=1") >> "$O/run.log" 2>&1 || fail gen "see $O/run.log"
  echo "== gsm8k plain"; "$R/.work/benchprep" greport "$G" "$O/gsm0.out"
  echo "== gsm8k calc tool"; "$R/.work/benchprep" greport "$G" "$O/gsm1.out"
fi
