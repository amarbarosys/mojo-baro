#!/usr/bin/env bash
# tokv3-gate: every check a Metis tokenizer passes before a run encodes a corpus with it. CPU only, about 2 minutes.
#   tokv3-gate.sh TOK_DIR C_DIR [OUT_DIR TOK_DIR/gate]     TOK_DIR/tokenizer.json; C_DIR = tokv3-corpus.sh output (hold/*.txt)
# 1 nfc     nfc_table.mojo equals the Python unicodedata oracle's table
# 2 hf      bpeq encode == HF tokenizers ids (oracle, line by line as bpeq encodes) on every held-out tail and on a probe
#           with non-NFC text; bpeq decode == the text, byte for byte
# 3 nfc-rev reverse arm: the same file with "normalizer": NFC must NOT pass the probe (HF would normalize, we never do)
# 4 llama   a tiny qwen3 GGUF (D256 L1, zero weights, this vocabulary, pre-type qwen2) from gguf_qwen3: llama-tokenize ids
#           (whole file, --no-escape) == bpeq ids (line by line) on every tail and the probe
# 5 spark   the engine's own tokenizer (serve/tokenizer.mojo through tools/baro-tokenize, reads the GGUF): ids == bpeq ids
# 6 tmpl    metis-template-gate.sh PASS on that GGUF
# 7 mutant  merges 0 and 300 swapped: the HF check and the llama check must both FAIL on it
# Result OUT/gate.txt, one PASS/FAIL line per check, exit 0 only when all seven pass.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
TD=$(realpath "${1:?TOK_DIR}"); C=$(realpath "${2:?C_DIR}"); O=${3:-$TD/gate}; mkdir -p "$O"; O=$(realpath "$O")
Q=${BPEQ:-$R/.work/tokv3/bpeq}; PY=${PY:-$R/.venv/bin/python}; LB=${LLAMA_BIN:-$HOME/Models/llama.cpp/build/bin}
L=${MOJO_LIBS:-$HOME/Projects/mojo/mojo-libs/libs}; TK=$TD/tokenizer.json
[ -x "$Q" ] && [ -s "$TK" ] && [ -d "$C/hold" ] && [ -x "$LB/llama-tokenize" ] || fail input "need $Q, $TK, $C/hold, $LB/llama-tokenize"
V=$(jq '(.model.vocab | length) + (.added_tokens | length)' "$TK")
: > "$O/gate.txt"; say() { echo "$*" | tee -a "$O/gate.txt"; }

# 1 nfc table
sed -n '/^python3 -I - > miniagi\/latent\/nfc_table.mojo <<.E.$/,/^E$/p' "$H/tokv3-gate.sh" | sed '1d;$d' > "$O/nfc_oracle.py"
python3 -I "$O/nfc_oracle.py" > "$O/nfc_table.mojo" || fail nfc "oracle"
cmp -s "$O/nfc_table.mojo" "$H/nfc_table.mojo" && say "PASS nfc table == unicodedata oracle" || say "FAIL nfc table differs from the oracle ($O/nfc_table.mojo)"

# the probe: decomposed accents, a lone combining mark, CRLF, tabs, specials, digits, an emoji with a joiner
printf 'Cafe\xcc\x81 re\xcc\x81sume\xcc\x81 \xe1\x84\x92\xe1\x85\xa1\xe1\x86\xab A\xcc\x8a\r\n\tx = 12345.678e-9;\r\n<|im_start|>user\n\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x92\xbb  \n\n\n<tool_call>{"a": "b\\n"}</tool_call><|im_end|>\n' > "$O/probe.txt"
hf() {  # TOK FILE OUT.u16
  "$PY" -I -c '
import sys, array
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1]); ids = array.array("H")
pieces = open(sys.argv[2], encoding="utf-8", newline="").read().split("\n")
for k, s in enumerate(pieces):
    s = s + ("\n" if k + 1 < len(pieces) else "")
    if s: ids.extend(t.encode(s, add_special_tokens=False).ids)
open(sys.argv[3], "wb").write(ids.tobytes())' "$1" "$2" "$3"
}
ll() {  # GGUF FILE OUT.u16
  LD_LIBRARY_PATH=$LB "$LB/llama-tokenize" -m "$1" -f "$2" --ids --no-bos --no-escape --log-disable 2> "$3.err" | tr -d '[] \n' | tr ',' '\n' \
    | "$PY" -I -c 'import sys, array; open(sys.argv[1], "wb").write(array.array("H", [int(x) for x in sys.stdin.read().split()]).tobytes())' "$3"
}
files=("$C"/hold/*.txt "$O/probe.txt")

# 2 hf parity + round trip
bad=0; n=0
for f in "${files[@]}"; do
  p=$(basename "$f" .txt); n=$((n + 1))
  "$Q" encode "$TK" "$f" "$O/$p.u16" > "$O/$p.enc" || fail encode "$p"
  "$Q" decode "$TK" "$O/$p.u16" "$O/$p.rt" || fail decode "$p"
  cmp -s "$f" "$O/$p.rt" || { say "FAIL round trip $p"; bad=1; }
  hf "$TK" "$f" "$O/$p.hf.u16" || fail oracle "$p"
  cmp -s "$O/$p.u16" "$O/$p.hf.u16" || { say "FAIL hf parity $p"; bad=1; }
done
[ $bad = 0 ] && say "PASS hf parity + byte-exact round trip on $n files"

# 3 reverse arm: an NFC normalizer must break the probe
jq -c '.normalizer = {type: "NFC"}' "$TK" > "$O/nfc-tok.json"
hf "$O/nfc-tok.json" "$O/probe.txt" "$O/probe.nfc.u16" || fail oracle nfc-rev
cmp -s "$O/probe.u16" "$O/probe.nfc.u16" && say "FAIL nfc-rev: the probe does not tell a normalizing tokenizer from ours" \
  || say "PASS nfc-rev: HF with an NFC normalizer differs on the probe, the shipped file (normalizer null) does not"

# 4 llama.cpp parity on a tiny GGUF
G=$O/gguf_tiny; DEF="-D LAT_D=256 -D LAT_H=4 -D LAT_L=1 -D LAT_FF=512 -D LAT_V=$V -D LAT_S=4096 -D LAT_QKN=1"
rm -f "$G"
# shellcheck disable=SC2086
(cd "$R" && ./.venv/bin/mojo build miniagi/latent/gguf_qwen3.mojo $DEF -I miniagi/latent -I miniagi/train -I kernels -I "$L/tokenizers/src" -I "$L/json/src" \
  -I "$L/uregex/src" -o "$G") > "$O/gguf-build.log" 2>&1 || fail build "gguf_qwen3 (see $O/gguf-build.log)"
: > "$O/empty.f32"
np=$({ "$G" "$O/empty.f32" "$TK" "$HOME/Models/qwen3-8b/tokenizer_config.json" x "$O/x.gguf" 2>&1 || true; } | sed -n 's/.*want >= \([0-9]*\).*/\1/p')  # the refusal names the size
[ -n "$np" ] || fail export "no parameter count from gguf_qwen3"
head -c "$np" /dev/zero > "$O/zero.f32"
export_gguf() { "$G" "$O/zero.f32" "$1" "$HOME/Models/qwen3-8b/tokenizer_config.json" metis-tokv3-tiny "$2" "$H/metis.jinja" > "$2.log" 2>&1 || fail export "$2"; }
export_gguf "$TK" "$O/tiny.gguf"
bad=0
for f in "${files[@]}"; do
  p=$(basename "$f" .txt)
  ll "$O/tiny.gguf" "$f" "$O/$p.ll.u16" || fail llama-tokenize "$p (see $O/$p.ll.u16.err)"
  [ -s "$O/$p.ll.u16" ] || { say "FAIL llama parity $p: no ids ($O/$p.ll.u16.err)"; bad=1; continue; }
  cmp -s "$O/$p.u16" "$O/$p.ll.u16" || { say "FAIL llama parity $p: $(cmp "$O/$p.u16" "$O/$p.ll.u16" 2>&1 | head -1)"; bad=1; }
done
PRE=qwen2; grep -qF '(?=(' "$TK" && PRE=superbpe  # the rule gguf_qwen3 writes into tokenizer.ggml.pre
[ $bad = 0 ] && say "PASS llama.cpp parity on $n files (llama-tokenize whole file == bpeq line by line, vocab $V, pre-type $PRE)"

# 5 the serving engine's tokenizer on the same GGUF
(cd "$R" && rm -f "$O/baro-tokenize" && ./.venv/bin/mojo build tools/baro-tokenize.mojo -I . -I serve -o "$O/baro-tokenize") > "$O/barotok-build.log" 2>&1 \
  || fail build "baro-tokenize (see $O/barotok-build.log)"
bad=0
for f in "${files[@]}"; do
  p=$(basename "$f" .txt)
  "$O/baro-tokenize" encode "$f" "$O/tiny.gguf" 2> "$O/$p.spark.err" \
    | "$PY" -I -c 'import sys, array; open(sys.argv[1], "wb").write(array.array("H", [int(x) for x in sys.stdin.read().split()]).tobytes())' "$O/$p.spark.u16" \
    || fail baro-tokenize "$p (see $O/$p.spark.err)"
  cmp -s "$O/$p.u16" "$O/$p.spark.u16" || { say "FAIL spark parity $p: $(cmp "$O/$p.u16" "$O/$p.spark.u16" 2>&1 | head -1)"; bad=1; }
done
[ $bad = 0 ] && say "PASS spark parity on $n files (serve/tokenizer.mojo on the GGUF == bpeq)"

# 6 template gate on that GGUF
if PORT=${PORT:-8794} "$H/metis-template-gate.sh" "$O/tiny.gguf" > "$O/template.log" 2>&1; then say "$(tail -1 "$O/template.log")"; else say "FAIL template gate (see $O/template.log)"; fi

# 7 mutant: one swapped merge pair must fail both parity checks
jq -c '.model.merges as $m | .model.merges[0] = $m[300] | .model.merges[300] = $m[0]' "$TK" > "$O/mutant.json"
export_gguf "$O/mutant.json" "$O/mutant.gguf"
mh=0; ml=0
for f in "${files[@]}"; do
  p=$(basename "$f" .txt)
  hf "$O/mutant.json" "$f" "$O/$p.mut.hf.u16" || fail oracle "mutant $p"
  cmp -s "$O/$p.u16" "$O/$p.mut.hf.u16" || mh=$((mh + 1))
  ll "$O/mutant.gguf" "$f" "$O/$p.mut.ll.u16" || fail llama-tokenize "mutant $p"
  cmp -s "$O/$p.u16" "$O/$p.mut.ll.u16" || ml=$((ml + 1))
done
[ $mh -gt 0 ] && [ $ml -gt 0 ] && say "PASS mutant: swapped merges 0 and 300 fail hf parity on $mh and llama parity on $ml of $n files" \
  || say "FAIL mutant: a swapped merge passed (hf differs on $mh, llama on $ml of $n files)"
rm -f "$O"/*.mut.*.u16 "$O"/*.rt "$O/zero.f32" "$O/mutant.gguf"
if grep -q '^FAIL' "$O/gate.txt" || [ "$(grep -c '^PASS' "$O/gate.txt")" -ne 7 ]; then fail gate "see $O/gate.txt"; fi
echo "PASS tokv3-gate: 7 of 7 checks, V $V, $TK"
exit 0

# The oracle that writes nfc_table.mojo (check 1 runs this text; regenerate the file with the same lines):
python3 -I - > miniagi/latent/nfc_table.mojo <<'E'
import unicodedata as u
unsafe=set()
for c in range(0x110000):
    if 0xD800<=c<=0xDFFF: continue
    ch=chr(c)
    if u.combining(ch)!=0 or u.normalize('NFC',ch)!=ch: unsafe.add(c)
    d=u.decomposition(ch)
    if d and not d.startswith('<'):
        p=[int(x,16) for x in d.split()]
        if len(p)==2 and u.normalize('NFC',chr(p[0])+chr(p[1]))==ch: unsafe.add(p[1])
for c in list(range(0x1161,0x1176))+list(range(0x11A8,0x11C3)): unsafe.add(c)
r=[];s=sorted(unsafe);a=b=s[0]
for c in s[1:]:
    if c==b+1: b=c
    else: r.append((a,b)); a=b=c
r.append((a,b))
print('"""Generated by miniagi/latent/tokv3-gate.sh (Python unicodedata %s oracle), never edited by hand: code point ranges' % u.unidata_version)
print('"lo hi" (6 hex digits each) that can make a string not NFC: canonical class != 0, NFC(c) != c, or second half of a')
print('canonical composition (NFC_Quick_Check No or Maybe). A string with none of them is NFC."""')
print('comptime NFC_UNSAFE = "%s"' % ''.join('%06x%06x'%x for x in r))
E
