#!/usr/bin/env bash
# tokv3-alt: what the algorithms we do NOT ship would buy, bytes per token on the held-out tails. Python HF tokenizers is the
# oracle here (no Mojo trainer exists for them, and none is built unless this says it pays). CPU only.
#   tokv3-alt.sh C_DIR SAMPLE.txt OUT_DIR [V 16384] [XMB 20]
#   unigram   HF Unigram, Metaspace pre-tokenizer (the SentencePiece shape), V tokens, on SAMPLE
#   xword     byte-level BPE with the llama.cpp `superbpe` pre-tokenizer (splits at digit groups only, merges cross spaces):
#             one stage, on XMB MB of SAMPLE (every k-th line). SuperBPE proper learns subwords first; this arm bounds what
#             merges across spaces can reach at this V. Lines are the units, so its training memory grows with the sample.
#   bpe       the same HF trainer with the Qwen pre-tokenizer on the same lines: the control for xword (same trainer, data)
# Writes OUT/alt.tsv "arm source bytes ids".
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
C=${1:?C_DIR}; S=${2:?SAMPLE}; O=${3:?OUT_DIR}; V=${4:-16384}; XMB=${5:-20}; PY=${PY:-$R/.venv/bin/python}
[ -s "$S" ] && [ -d "$C/hold" ] || fail input "need $S and $C/hold"
mkdir -p "$O"
"$PY" -I - "$C/hold" "$S" "$O" "$V" "$XMB" <<'EOF' || fail oracle "see output"
import sys, os, glob, time
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex
hold, sample, out, V, xmb = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
SP = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
QW = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
def lines(limit):  # every k-th line: the sample is written source by source, its head is one source
    step = max(1, -(-os.path.getsize(sample) // limit))
    with open(sample, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i % step == 0: yield l
def score(t, arm, w):
    for h in sorted(glob.glob(hold + "/*.txt")):
        txt = open(h, encoding="utf-8").read(); ids = 0
        for l in txt.split("\n"): ids += len(t.encode(l + "\n", add_special_tokens=False).ids)
        w.write("%s\t%s\t%d\t%d\n" % (arm, os.path.basename(h)[:-4], len(txt.encode()), ids)); w.flush()
def bl(): return pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
arms = {
  "unigram": (lambda: (Tokenizer(models.Unigram()), pre_tokenizers.Metaspace(),
              trainers.UnigramTrainer(vocab_size=V, special_tokens=SP, unk_token="<unk>", show_progress=False)), 10**12),
  "bpe": (lambda: (Tokenizer(models.BPE()), pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QW), "isolated"), bl()]),
          trainers.BpeTrainer(vocab_size=V, special_tokens=SP, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)), xmb * 10**6),
  "xword": (lambda: (Tokenizer(models.BPE()), pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(r"\p{N}+"), "isolated"),
            pre_tokenizers.Split(Regex(r"(?=(\d{3})+(?!\d))"), "isolated"), bl()]),
            trainers.BpeTrainer(vocab_size=V, special_tokens=SP, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
                                max_token_length=24)), xmb * 10**6),
}
with open(out + "/alt.tsv", "a") as w:
    for arm in sys.argv[6:] or ["unigram", "bpe", "xword"]:
        t, pre, tr = arms[arm][0](); t.pre_tokenizer = pre
        if arm != "unigram": t.decoder = decoders.ByteLevel()
        t0 = time.time(); t.train_from_iterator(lines(arms[arm][1]), tr); t.save("%s/%s.json" % (out, arm))
        print(arm, "trained in %.0f s" % (time.time() - t0), flush=True); score(t, arm, w)
EOF
echo "DONE alt -> $O/alt.tsv"
