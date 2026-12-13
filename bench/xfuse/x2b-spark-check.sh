#!/usr/bin/env bash
# x2b-spark-check.sh: xfuse X2b gate (docs/design/xfuse.md sections 4 and 5) for the dense engines.
#   Llama-3.1-8B (serve/spark.mojo): hid checks 1 to 6, spark embeds (soft prefix) equality, reverse arm and error lines,
#   old-engine identity on three prompts, then the atomic install of the engine the coordinator reads.
#   Forge-1 Gemma-4-E2B (serve/gemma4.mojo): hid checks 1, 2, 5, 6 and 4 when llama.cpp loads the file.
# Run: gpu-wait run --timeout 1800 --vram 12 --mem 16 -- bash -c "cd REPO && bash bench/xfuse/x2b-spark-check.sh"
# Everything the GPU jobs read is set inside this script (gpu-wait drops the caller's env and stdin). Work files go to
# .work/xfuse/t4/check, small receipts to exchange/receipts/xfuse/t4/. Exit 0 only when every step passed; the first
# failure prints "FAIL <step>: <reason>" and exits 1. Env: X2B_ENGINE / X2B_BASE (prebuilt engines, stamped by source sha),
# X2B_BUILD_ONLY=1 builds engines, tokenizer and the Gemma pack and stops (no GPU), X2B_NO_INSTALL=1 skips the install, X2B_GEMMA=0 skips the Gemma part (then the run is not the done check).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
T=$REPO/.work/xfuse/t4
OUT=$T/check
RC=$REPO/exchange/receipts/xfuse/t4
XF=$HOME/.cache/baro/xfuse/llama31-8b
PACK=$XF/pack
GGUF=$HOME/Models/llama-3.1-8b-instruct-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
GGGUF=$HOME/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf
GPACK=$T/gemma/pack
MOJO=$REPO/.venv/bin/mojo
NEW=${X2B_ENGINE:-$T/newf32/engine}
BASE=${X2B_BASE:-$T/basef32/engine-base}
GNEW=$T/gnew/engine
BT=$T/baro-tokenize
LAYER=30
H=4096
GH=1536
GLAYER=20
PADID=128012
SUMMARY=$OUT/SUMMARY.txt

fail() { echo "FAIL $1: $2" | tee -a "$SUMMARY"; exit 1; }
ok() { echo "PASS $1: $2" | tee -a "$SUMMARY"; }
unv() { echo "UNVERIFIED $1: $2" | tee -a "$SUMMARY"; }

ENG_PID=""
ENG_NAME=""
ENG_PACK=$PACK
cleanup() {
  exec 3>&- || true
  if [ -n "$ENG_PID" ] && kill -0 "$ENG_PID" 2>/dev/null; then kill "$ENG_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

rm -rf "$OUT"
mkdir -p "$OUT" "$RC"
: > "$SUMMARY"

ENG_NEED=12000
vram_free_mb() { # free VRAM of the card with the largest total, from sysfs
  local f tt uu t=0 u=0
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    tt=$(cat "$f" 2>/dev/null || echo 0)
    uu=$(cat "${f%total}used" 2>/dev/null || echo 0)
    if [ "$tt" -gt "$t" ]; then t=$tt; u=$uu; fi
  done
  echo $(( (t - u) / 1048576 ))
}
eng_start() {
  ENG_NAME=$1
  local eng=$2
  shift 2
  local attempt=0 w=0 t died
  while [ "$(vram_free_mb)" -lt $((ENG_NEED + 512)) ] && [ $w -lt 180 ]; do w=$((w + 1)); sleep 5; done
  while true; do
    attempt=$((attempt + 1))
    rm -f "$OUT/$ENG_NAME.in"
    mkfifo "$OUT/$ENG_NAME.in"
    (exec env BARO_SERVE=1 BARO_PACK="$ENG_PACK" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 "$@" "$eng" < "$OUT/$ENG_NAME.in" > "$OUT/$ENG_NAME.out" 2> "$OUT/$ENG_NAME.err") &
    ENG_PID=$!
    exec 3> "$OUT/$ENG_NAME.in"
    t=0
    died=0
    until grep -q -F '"ready":true' "$OUT/$ENG_NAME.out" 2>/dev/null; do
      if ! kill -0 "$ENG_PID" 2>/dev/null; then died=1; break; fi
      t=$((t + 1))
      [ $t -lt 900 ] || fail "start $ENG_NAME" "no ready line after 450 s"
      sleep 0.5
    done
    [ $died = 0 ] && break
    exec 3>&-
    wait "$ENG_PID" 2>/dev/null || true
    ENG_PID=""
    if grep -q -i -E 'OutOfMemory|out of memory' "$OUT/$ENG_NAME.err" && [ $attempt -lt 8 ]; then
      echo "start $ENG_NAME: the card is full (other jobs hold VRAM), retry $attempt in 60 s" | tee -a "$OUT/vram.txt"
      sleep 60
      continue
    fi
    fail "start $ENG_NAME" "engine exited before the ready line: $(tail -c 300 "$OUT/$ENG_NAME.err")"
  done
  echo "$ENG_NAME ready $(vram_of "$ENG_PID") (vram_mb gtt_mb of the engine process; sysfs vram_used_mb $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -n 1) / 1048576 )))" >> "$OUT/vram.txt"
}

vram_of() { # PID -> "vram_mb gtt_mb": drm-memory-vram and -gtt summed over the distinct drm-client-id of /proc/PID/fdinfo (xfuse spec 3.2)
  awk 'FNR==1{id=""} /^drm-client-id:/{id=$2} /^drm-memory-vram:/{v[id]=$2} /^drm-memory-gtt:/{g[id]=$2} END{for(i in v) tv+=v[i]; for(i in g) tg+=g[i]; printf "%d %d\n", tv/1024, tg/1024}' /proc/"$1"/fdinfo/* 2>/dev/null || echo "0 0"
}

eng_send() { printf '%s\n' "$1" >&3; }

eng_done() {
  local id=$1 to=${2:-900} t=0
  until grep -q -E "^\{\"id\":$id,\"(done|error)\"" "$OUT/$ENG_NAME.out"; do
    kill -0 "$ENG_PID" 2>/dev/null || fail "request $ENG_NAME#$id" "engine died: $(tail -c 300 "$OUT/$ENG_NAME.err")"
    t=$((t + 1))
    [ $t -lt $((to * 2)) ] || fail "request $ENG_NAME#$id" "no done or error line after $to s"
    sleep 0.5
  done
}

eng_stop() {
  echo "$ENG_NAME end $(vram_of "$ENG_PID")" >> "$OUT/vram.txt"
  exec 3>&-
  local t=0
  while kill -0 "$ENG_PID" 2>/dev/null; do
    t=$((t + 1))
    if [ $t -gt 120 ]; then kill "$ENG_PID" 2>/dev/null || true; fail "stop $ENG_NAME" "engine did not exit after stdin EOF"; fi
    sleep 0.5
  done
  wait "$ENG_PID" || fail "stop $ENG_NAME" "engine exit code non-zero"
  ENG_PID=""
}

idlist() { tr -s ' \n' ',,' < "$1" | sed 's/^,//; s/,$//'; }

req() {
  local ids=$2
  [ -f "$ids" ] && ids=$(idlist "$ids")
  printf '{"id":%s,"prompt":[%s],"n":%s,"spec":false,"stop":%s%s}' "$1" "$ids" "$3" "${STOPS:-[[128009],[128001]]}" "${4:+,$4}"
}

toks_of() { sed -n "s/^{\"id\":$2,\"tok\":\(-\{0,1\}[0-9]\{1,\}\)}\$/\1/p" "$1" | tr '\n' ' ' | sed 's/ $//'; }
line_of() { grep -F "\"id\":$2,$3" "$1" | head -n 1; }
err_has() { # OUT ID SUBSTRING: the error line of ID names SUBSTRING
  local l
  l=$(grep -E "^\{\"id\":$2,\"error\"" "$1" | head -n 1 || true)
  [ -n "$l" ] || return 1
  case "$l" in *"$3"*) return 0 ;; *) return 1 ;; esac
}
hid_rows_of() { sed -n "s/^{\"id\":$2,\"hid\":{\"rows\":\([0-9]*\),.*/\1/p" "$1" | head -n 1; }

# llama.cpp oracle for the layer convention (check 4). hidden-probe-dump needs a llama-eval-callback with the LLAMA_DUMP_DIR patch
# (~/Brain/mojo/mojo-baro/2026-09-12-llamacpp-dump-patch.md); the imports clone was updated on 2026-12-01 and the patch is gone, so the
# tool prints three values per tensor. This private dumper links the built libllama and writes the same data.bin / index.txt layout.
LL=$HOME/Projects/imports/llama.cpp
ldump_build() {
  [ -x "$T/ldump" ] && return 0
  cat > "$T/ldump.cpp" <<'CPP'
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
struct Ud { std::string name; std::vector<float> rows; };
static bool cb(struct ggml_tensor * t, bool ask, void * p) {
    Ud * u = (Ud *) p;
    if (strcmp(t->name, u->name.c_str()) != 0) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "tensor %s is not f32\n", t->name); exit(3); }
    u->rows.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, u->rows.data(), 0, ggml_nbytes(t));
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: ldump MODEL LAYER OUTDIR IDS_FILE...\n"); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    int layer = atoi(argv[2]);
    std::string out = argv[3];
    FILE * fd = fopen((out + "/data.bin").c_str(), "wb");
    FILE * fi = fopen((out + "/index.txt").c_str(), "w");
    if (!fd || !fi) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 2; }
    long off = 0;
    for (int a = 4; a < argc; a++) {
        std::vector<llama_token> ids;
        { std::ifstream f(argv[a]); long v; while (f >> v) ids.push_back((llama_token) v); }
        Ud ud;
        ud.name = "l_out-" + std::to_string(layer);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = 4096; cp.n_threads = 8; cp.n_threads_batch = 8;
        cp.cb_eval = cb; cp.cb_eval_user_data = &ud;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }
        if (llama_decode(ctx, llama_batch_get_one(ids.data(), (int32_t) ids.size())) != 0) { fprintf(stderr, "decode failed\n"); return 2; }
        if (ud.rows.empty()) { fprintf(stderr, "%s was not seen\n", ud.name.c_str()); return 2; }
        fwrite(ud.rows.data(), 4, ud.rows.size(), fd);
        fprintf(fi, "%s f32 %ld %zu\n", ud.name.c_str(), off, ud.rows.size());
        off += (long) ud.rows.size() * 4;
        llama_free(ctx);
    }
    fclose(fd);
    fclose(fi);
    llama_model_free(model);
    return 0;
}
CPP
  g++ -O1 -std=c++17 "$T/ldump.cpp" -I"$LL/include" -I"$LL/ggml/include" -L"$LL/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LL/build/bin" -o "$T/ldump" > "$T/ldump.build.log" 2>&1 \
    || fail ldump-build "$(grep -m1 'error' "$T/ldump.build.log" | cut -c1-200)"
}
ldump_run() { # MODEL LAYER OUTDIR IDS... : cached on the sha of model path, layer and ids files
  local model=$1 layer=$2 outd=$3
  shift 3
  local key
  key=$( { echo "$model $layer"; cat "$@"; } | sha256sum | cut -d' ' -f1)
  if [ -s "$outd/index.txt" ] && [ "$(cat "$outd/key" 2>/dev/null)" = "$key" ]; then return 0; fi
  ldump_build
  rm -rf "$outd"
  mkdir -p "$outd"
  HIP_VISIBLE_DEVICES=-1 "$T/ldump" "$model" "$layer" "$outd" "$@" > "$outd.log" 2>&1 || return 1
  echo "$key" > "$outd/key"
}

# ---- python oracles (numpy; files and bytes only) -------------------------------------------------------------------
bhid_check() { # FILE LAYER POS0 NPROMPT HIDDEN EXPECT_TOKS_FILE FLAGS(0|1|any)
  python3 -I - "$@" <<'EOF'
import os, struct, sys
f, layer, pos0, npr, hid, toks, flags = sys.argv[1:8]
layer, pos0, npr, hid = int(layer), int(pos0), int(npr), int(hid)
exp = [int(x) for x in open(toks).read().split()]
raw = open(f, 'rb').read(32)
magic, ver, n, h, l, p0, np_, fl = struct.unpack('<4s7I', raw)
bad = []
if magic != b'BHID': bad.append('magic %r' % magic)
if ver != 1: bad.append('version %d' % ver)
if n != len(exp): bad.append('n_rows %d != expected %d' % (n, len(exp)))
if h != hid: bad.append('n_embd %d != %d' % (h, hid))
if l != layer: bad.append('layer %d != %d' % (l, layer))
if p0 != pos0: bad.append('pos0 %d != %d' % (p0, pos0))
if np_ != npr: bad.append('n_prompt %d != %d' % (np_, npr))
if flags != 'any' and fl != int(flags): bad.append('flags %d != %d' % (fl, int(flags)))
size = os.path.getsize(f)
if size != 32 + 4 * n + 4 * n * h: bad.append('size %d != %d' % (size, 32 + 4 * n + 4 * n * h))
if not bad:
    tk = struct.unpack('<%di' % n, open(f, 'rb').read()[32:32 + 4 * n])
    if list(tk) != exp: bad.append('tok[r] differs from the fed ids at row %d' % next(i for i in range(n) if tk[i] != exp[i]))
if bad:
    print('; '.join(bad)); sys.exit(1)
print('n_rows=%d flags=%d size=%d' % (n, fl, size))
EOF
}

bhid_vs_dump() { # HIDFILE DUMPFILE LAYER HIDDEN LAYERS "pos:block pos:block ..."
  python3 -I - "$@" <<'EOF'
import struct, sys
f, d, layer, h, nl, pairs = sys.argv[1:7]
layer, h, nl = int(layer), int(h), int(nl)
b = open(f, 'rb').read()
n = struct.unpack('<I', b[8:12])[0]
pos0 = struct.unpack('<I', b[20:24])[0]
dump = open(d, 'rb').read()
for pr in pairs.split():
    pos, blk = map(int, pr.split(':'))
    r = pos - pos0
    if not 0 <= r < n: print('position %d is not a row of %s' % (pos, f)); sys.exit(1)
    row = b[32 + 4 * n + r * h * 4: 32 + 4 * n + (r + 1) * h * 4]
    o = (blk * nl + layer) * h * 4
    ref = dump[o:o + h * 4]
    if len(ref) != h * 4: print('dump block %d is missing' % blk); sys.exit(1)
    if row != ref: print('row of position %d differs from dump block %d layer %d' % (pos, blk, layer)); sys.exit(1)
print('rows %s equal their BARO_DUMP_LAYERS slices' % pairs)
EOF
}

rowstats() { # FILE_A FILE_B ROW_LO ROW_HI : rows [lo, hi) of two .bhid files with pos0 0, a against b
  python3 -I - "$@" <<'EOF'
import struct, sys
import numpy as np
fa, fb, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def rows(f):
    b = open(f, 'rb').read()
    n, h = struct.unpack('<II', b[8:16])
    return np.frombuffer(b, dtype='<f4', offset=32 + 4 * n).reshape(n, h).astype(np.float64)
a, b = rows(fa)[lo:hi], rows(fb)[lo:hi]
rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
print('rows %d..%d n=%d median_relL2=%.5f max_relL2=%.5f min_cos=%.6f mean_cos=%.6f' % (lo, hi, hi - lo, np.median(rel), rel.max(), cos.min(), cos.mean()))
print('MED %.8f MINCOS %.8f' % (np.median(rel), cos.min()))
EOF
}

cos_llama() { # DUMPDIR OURPREFIX LAYER HIDDEN N all|last : row cosines of our .bhid files (OURPREFIX<i>.bhid) against llama.cpp l_out-LAYER
  python3 -I - "$@" <<'EOF'
import struct, sys
import numpy as np
dd, pre, layer, h, n, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
ents = []
for line in open(dd + '/index.txt'):
    p = line.split()
    if len(p) >= 4 and p[0] == 'l_out-%d' % layer: ents.append((int(p[-2]), int(p[-1])))
if len(ents) != n: print('llama.cpp dump holds %d l_out-%d occurrences, expected %d' % (len(ents), layer, n)); sys.exit(1)
ldata = open(dd + '/data.bin', 'rb').read()
coss = []
for i in range(n):
    b = open('%s%d.bhid' % (pre, i), 'rb').read()
    nr, hh = struct.unpack('<II', b[8:16])
    ours = np.frombuffer(b, dtype='<f4', offset=32 + 4 * nr).reshape(nr, hh).astype(np.float64)
    o, ne = ents[i]
    want = nr * h if mode == 'all' else h
    if ne != want: print('prompt %d: llama.cpp has %d rows, ours %d, mode %s' % (i, ne // h, nr, mode)); sys.exit(1)
    ref = np.frombuffer(ldata, dtype='<f4', count=ne, offset=o).reshape(-1, h).astype(np.float64)
    a = ours if mode == 'all' else ours[-1:]
    coss.append((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1)))
allc = np.concatenate(coss)
print('prompts=%d rows=%d mean_cos=%.6f min_cos=%.6f' % (n, len(allc), allc.mean(), allc.min()))
print('MEAN %.8f' % allc.mean())
EOF
}

# ---- 0. prerequisites ------------------------------------------------------------------------------------------------
[ -f "$XF/DONE" ] || fail prereq "$XF/DONE is missing: the Llama-3.1-8B pack is not built (see the X2b brief)"
want_sha=$(sed -n 's/^\([0-9a-f]\{64\}\)  pack\/pack.bin$/\1/p' "$XF/DONE")
have_sha=$(sed -n 's/.*"pack_sha256": "\([0-9a-f]*\)".*/\1/p' "$PACK/identity.json")
[ -n "$want_sha" ] && [ "$want_sha" = "$have_sha" ] || fail prereq "pack sha256 in DONE ($want_sha) is not the one in identity.json ($have_sha)"
grep -q '^comptime TMAX = 16384$' "$PACK/profile.mojo" || fail prereq "the Llama pack profile.mojo does not hold TMAX 16384"
[ -f "$GGUF" ] || fail prereq "$GGUF is missing"

build_engine() { # SRC OUT PROFILEDIR [DEFINES...]: build when the source sha stamp differs
  local src=$1 out=$2 prof=$3
  shift 3
  local sha
  sha=$( { cat "$src"; echo "$*"; } | sha256sum | cut -d' ' -f1)
  if [ -x "$out" ] && [ "$(cat "$out.srcsha" 2>/dev/null)" = "$sha" ]; then return 0; fi
  echo "build $out from $src with $* (stamp $sha)"
  mkdir -p "$(dirname "$out")"
  rm -f "$out"
  systemd-run --user --scope -q -p MemoryMax=24G "$MOJO" build "$src" "$@" -I "$prof" -I "$REPO" -I kernels -I serve -I tools -o "$out" > "$out.build.log" 2>&1 \
    || fail "build $(basename "$out")" "$(grep -m1 'error:' "$out.build.log" | cut -c1-200)"
  echo "$sha" > "$out.srcsha"
}
SPARK_DEFS="-D WMMA_TB=1 -D WMMA_C_F16=0"
mkdir -p "$T/base"
git show e607b7b:serve/spark.mojo > "$T/base/spark_base.mojo"
# shellcheck disable=SC2086
build_engine "$T/base/spark_base.mojo" "$BASE" "$PACK" $SPARK_DEFS
# shellcheck disable=SC2086
build_engine "$REPO/serve/spark.mojo" "$NEW" "$PACK" $SPARK_DEFS
[ -x "$BT" ] || systemd-run --user --scope -q -p MemoryMax=12G "$MOJO" build tools/baro-tokenize.mojo -I serve -I . -I tools -o "$BT" > "$T/baro-tokenize.build.log" 2>&1 || fail build-tokenizer "$(grep -m1 'error:' "$T/baro-tokenize.build.log")"
ok prereq "pack sha256 $have_sha, base engine $(sha256sum "$BASE" | cut -c1-12), new engine $(sha256sum "$NEW" | cut -c1-12), TMAX 16384, f32 KV (spark.mojo int8 KV is not valid, see the T4 report)"

if [ "${X2B_GEMMA:-1}" != 0 ]; then
  [ -f "$GGGUF" ] || fail gemma-prereq "$GGGUF is missing"
  [ -x "$T/gemma4-pack" ] || systemd-run --user --scope -q -p MemoryMax=12G "$MOJO" build tools/gemma4-pack.mojo -I serve -I tools -o "$T/gemma4-pack" > "$T/gemma4-pack.build.log" 2>&1 || fail gemma-prereq "gemma4-pack build"
  [ -f "$GPACK/index.txt" ] || { mkdir -p "$GPACK"; "$T/gemma4-pack" "$GGGUF" "$GPACK" --tmax 16384 > "$T/gemma-pack.log" 2>&1 || fail gemma-prereq "gemma4-pack: $(tail -n 1 "$T/gemma-pack.log")"; }
  grep -q '^comptime TMAX = 16384$' "$GPACK/profile.mojo" || fail gemma-prereq "the Gemma pack profile.mojo does not hold TMAX 16384"
  build_engine "$REPO/serve/gemma4.mojo" "$GNEW" "$GPACK"
fi
if [ "${X2B_BUILD_ONLY:-0}" = 1 ]; then echo "BUILD ONLY: engines and packs are ready"; exit 0; fi
# ---- 1. prompts and the .bemb files ---------------------------------------------------------------------------------
P=$OUT/prompts
mkdir -p "$P"
chat() { printf '<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n' "$1" > "$P/$2.txt"; "$BT" encode "$P/$2.txt" "$GGUF" > "$P/$2.ids" 2> "$P/$2.err" || fail tokenize "$2: $(head -c 200 "$P/$2.err")"; }
chat "Name three primary colors in one short sentence." p1
chat "What is 17 times 3? Answer with the number only." p2
chat "Write the word hello in French, nothing else." p3
chat "Write a paragraph of about 120 words about autumn leaves." p5
long=""
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24; do long="$long The quick brown fox jumps over the lazy dog near the river bank."; done
chat "$long Reply with the single word OK." p4
for p in p1 p2 p3 p4 p5; do
  [ "$(head -n 1 "$P/$p.ids")" = 128000 ] || fail tokenize "$p does not start with the BOS id 128000"
  [ "$(grep -c '^128000$' "$P/$p.ids")" = 1 ] || fail tokenize "$p holds more than one BOS"
done
NP1=$(wc -l < "$P/p1.ids")
NP4=$(wc -l < "$P/p4.ids")
[ "$NP4" -gt 260 ] && [ $((NP4 + 16000)) -le 16384 ] || fail tokenize "p4 has $NP4 ids: it needs more than 258 (three prefill chunks) and room for n=16000 in TMAX 16384"
ok prompts "p1 $NP1 ids, p2 $(wc -l < "$P/p2.ids"), p3 $(wc -l < "$P/p3.ids"), p4 $NP4 (three prefill chunks of 128)"

mkbemb() { # OUT NTOK NEMBD NPOS TOKIDS...: header, rope positions (j, j, j), then the pack's own embedding rows of the ids
  local out=$1 ntok=$2 nembd=$3 npos=$4
  shift 4
  python3 -I - "$out" "$ntok" "$nembd" "$npos" <<'EOF'
import struct, sys
out, ntok, nembd, npos = sys.argv[1], *map(int, sys.argv[2:5])
b = b'BEMB' + struct.pack('<IIII', 1, ntok, nembd, npos)
for j in range(ntok): b += struct.pack('<iii', j, j, j)
open(out, 'wb').write(b)
EOF
  local t
  for t in "$@"; do dd if="$PACK/pack.bin" bs=$((H * 4)) skip="$t" count=1 status=none >> "$out"; done
}
# the rows come from the pack's token_embd.weight (index.txt line 1: f32 at offset 0, VOCAB x H): row t sits at t * H * 4
[ "$(sed -n '1p' "$PACK/index.txt")" = "token_embd.weight f32 0 525336576" ] || fail bemb "index.txt does not start with token_embd.weight f32 0 525336576"
mapfile -t P1IDS < "$P/p1.ids"
mapfile -t P3IDS < "$P/p3.ids"
TLO=5
TN=4
TA=("${P1IDS[@]:$TLO:$TN}")
TB=("${P3IDS[@]:$TLO:$TN}")
mkbemb "$OUT/a.bemb" $TN $H $TN "${TA[@]}"
mkbemb "$OUT/b.bemb" $TN $H $TN "${TB[@]}"
mkbemb "$OUT/c-width.bemb" $TN 4095 $TN "${TA[@]}"
mkbemb "$OUT/d-count.bemb" $((TN + 1)) $H $((TN + 1)) "${TA[@]}" "${TB[0]}"
mkbemb "$OUT/e-npos.bemb" $TN $H 7 "${TA[@]}"
printf 'NOPE' > "$OUT/f-magic.bemb"
dd if=/dev/zero bs=1 count=16 status=none >> "$OUT/f-magic.bemb"
[ "$(stat -c %s "$OUT/a.bemb")" = $((20 + 12 * TN + 4 * TN * H)) ] || fail bemb "a.bemb has the wrong size"
cmp -s -n $((H * 4)) -i "$((20 + 12 * TN))":"$((${TA[0]} * H * 4))" "$OUT/a.bemb" "$PACK/pack.bin" || fail bemb "row 0 of a.bemb is not the pack's embedding row of token ${TA[0]}"
ok bemb "a.bemb = pack rows of ${TA[*]}, b.bemb = rows of ${TB[*]} (dd bs=$((H * 4)) skip=token from token_embd.weight)"

# prompt with the run replaced by the pad id, and a copy with two runs
{ for i in "${!P1IDS[@]}"; do if [ "$i" -ge $TLO ] && [ "$i" -lt $((TLO + TN)) ]; then echo $PADID; else echo "${P1IDS[$i]}"; fi; done; } > "$P/p1pad.ids"
{ cat "$P/p1pad.ids"; echo $PADID; } > "$P/p1pad2.ids"

# cut prompts for the BARO_DUMP_LAYERS oracle: rows of earlier positions need their own run on the cut prompt
head -n 6 "$P/p1.ids" > "$P/p1cut6.ids"
head -n 12 "$P/p1.ids" > "$P/p1cut12.ids"

# ---- 2. identity: unmodified engine vs the new engine without any new field, and the inert guards ----------------------
echo "GPU: Llama sessions base, new, hid, hid-oracle, embeds, probe: about 6 x 40 s"
eng_start base "$BASE"
for i in 1 2 3 5; do eng_send "$(req $i "$P/p$i.ids" 16000)"; eng_done $i; done
eng_stop
cp "$OUT/base.out" "$OUT/base.keep"

eng_start new "$NEW"
for i in 1 2 3 5; do eng_send "$(req $i "$P/p$i.ids" 16000)"; eng_done $i; done
eng_send "$(req 4 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/inert.bhid\"")"
eng_done 4
eng_send "$(req 6 "$P/p1.ids" 16000)"
eng_done 6
eng_stop
for i in 1 2 3 5; do
  a=$(toks_of "$OUT/base.out" $i)
  b=$(toks_of "$OUT/new.out" $i)
  [ -n "$a" ] || fail identity "p$i: the base engine produced no tokens"
  [ "$a" = "$b" ] || fail identity "p$i: the new engine's ids differ from the unmodified engine (first differing field: $(diff <(echo "$a" | tr ' ' '\n') <(echo "$b" | tr ' ' '\n') | head -n 2 | tr '\n' ' '))"
  grep -q -E "^\{\"id\":$i,\"done\":true,.*\"finish\":\"stop\"" "$OUT/new.out" || fail identity "p$i: the request did not end with finish stop (n=16000, stop list eos)"
done
[ "$(toks_of "$OUT/new.out" 1)" = "$(toks_of "$OUT/new.out" 6)" ] || fail identity "p1 differs after an error request on the same engine"
ok identity "new engine = unmodified engine on 4 prompts (p1 p2 p3 and the 120-word paragraph p5): $(for i in 1 2 3 5; do echo -n "p$i $(toks_of "$OUT/new.out" $i | wc -w) ids; "; done)"
err_has "$OUT/new.out" 4 "BARO_HID=1" || fail inert-flag "a hidden_layer request on an engine without BARO_HID=1 did not answer the error line: $(grep -E '^\{"id":4' "$OUT/new.out" | head -n 1)"
[ ! -e "$OUT/inert.bhid" ] || fail inert-flag "the engine without BARO_HID wrote a file"
ok hid-5a "field on an engine without BARO_HID=1 -> $(grep -E '^\{"id":4' "$OUT/new.out" | head -n 1 | cut -c1-120), engine alive (request 6 answered)"

# ---- 3. hid, served path (prefill on): determinism, offsets, errors, flag bit 0 --------------------------------------
fedtok() { # PROMPT_IDS_FILE GEN_TOKS_STRING POS0 NROWS -> the fed ids at positions pos0 .. pos0+nrows-1
  python3 -I - "$1" "$2" "$3" "$4" <<'EOF'
import sys
p = [int(x) for x in open(sys.argv[1]).read().split()]
g = [int(x) for x in sys.argv[2].split()]
pos0, n = int(sys.argv[3]), int(sys.argv[4])
print(' '.join(str((p + g)[pos0 + r]) for r in range(n)))
EOF
}
eng_start hid "$NEW" BARO_HID=1
eng_send "$(req 11 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h11.bhid\",\"hidden_from\":0")"
eng_done 11
eng_send "$(req 12 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h12.bhid\",\"hidden_from\":0")"
eng_done 12
eng_send "$(req 13 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h13.bhid\",\"hidden_from\":5")"
eng_done 13
eng_send "$(req 14 "$P/p4.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h14.bhid\",\"hidden_from\":0")"
eng_done 14
eng_send "$(req 15 "$P/p4.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h15.bhid\",\"hidden_from\":150")"
eng_done 15
for i in 1 2 3; do eng_send "$(req $((20 + i)) "$P/p$i.ids" 16000)"; eng_done $((20 + i)); done
eng_send "$(req 24 "$P/p5.ids" 16000)"
eng_done 24
eng_send "$(req 30 "$P/p1.ids" 16000 "\"hidden_layer\":99,\"hidden_file\":\"$OUT/h30.bhid\"")"
eng_done 30
eng_send "$(req 31 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"rel.bhid\"")"
eng_done 31
eng_send "$(req 32 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER")"
eng_done 32
eng_send "$(req 33 "$P/p1.ids" 16000 "\"hidden_file\":\"$OUT/h33.bhid\"")"
eng_done 33
eng_send "$(req 34 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h34.bhid\",\"hidden_from\":99999")"
eng_done 34
eng_send "$(req 35 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"/dev/null/h35.bhid\"")"
eng_done 35
eng_send "$(req 36 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/h36.bhid\",\"embeds\":[\"$OUT/a.bemb\"],\"embeds_pad\":$PADID")"
eng_done 36
eng_send "$(req 37 "$P/p1.ids" 16000)"
eng_done 37
eng_stop

G11=$(toks_of "$OUT/hid.out" 11)
G12=$(toks_of "$OUT/hid.out" 12)
G14=$(toks_of "$OUT/hid.out" 14)
for id in 11 12 13 14 15; do [ -f "$OUT/h$id.bhid" ] || fail hid-file "request $id wrote no file: $(grep -E "^\{\"id\":$id," "$OUT/hid.out" | grep -v tok | head -n 3)"; done
[ -z "$(find "$OUT" -maxdepth 1 -name '*.bhid.tmp' ! -name 'h3*' ! -name 'h36*' -print -quit)" ] || fail hid-file "a .tmp file is left behind after a finished dump"
# (1) determinism
[ "$(sha256sum < "$OUT/h11.bhid")" = "$(sha256sum < "$OUT/h12.bhid")" ] || fail hid-1 "the same request twice gave two sha256 values"
ok hid-1 "determinism: h11 = h12 sha256 $(sha256sum < "$OUT/h11.bhid" | cut -c1-16), $(stat -c %s "$OUT/h11.bhid") bytes"
# (6) header, size, tok[r]; hid line numbers
n11=$(( NP1 + $(echo "$G11" | wc -w) - 1 ))
echo "$(fedtok "$P/p1.ids" "$G11" 0 "$n11")" > "$OUT/exp11.toks"
r=$(bhid_check "$OUT/h11.bhid" $LAYER 0 "$NP1" $H "$OUT/exp11.toks" 1) || fail hid-6 "h11: $r"
[ "$(hid_rows_of "$OUT/hid.out" 11)" = "$n11" ] || fail hid-6 "hid line rows $(hid_rows_of "$OUT/hid.out" 11) != $n11 (n_prompt $NP1 + n_generated - 1)"
[ "$(stat -c %s "$OUT/h11.bhid")" = $(( (32 + 4 * n11 + 4 * n11 * H) )) ] || fail hid-6 "size of h11"
n13=$(( n11 - 5 ))
echo "$(fedtok "$P/p1.ids" "$G11" 5 "$n13")" > "$OUT/exp13.toks"
r13=$(bhid_check "$OUT/h13.bhid" $LAYER 5 "$NP1" $H "$OUT/exp13.toks" 1) || fail hid-6 "h13 (hidden_from 5): $r13"
cmp -s -n $((4 * n13 * H)) -i "$((32 + 4 * n13)):$((32 + 4 * n11 + 5 * H * 4))" "$OUT/h13.bhid" "$OUT/h11.bhid" || fail hid-6 "rows of hidden_from 5 differ from rows 5.. of the full dump"
n14=$(( NP4 + $(echo "$G14" | wc -w) - 1 ))
echo "$(fedtok "$P/p4.ids" "$G14" 0 "$n14")" > "$OUT/exp14.toks"
r14=$(bhid_check "$OUT/h14.bhid" $LAYER 0 "$NP4" $H "$OUT/exp14.toks" 1) || fail hid-6 "h14: $r14"
n15=$(( n14 - 150 ))
echo "$(fedtok "$P/p4.ids" "$G14" 150 "$n15")" > "$OUT/exp15.toks"
r15=$(bhid_check "$OUT/h15.bhid" $LAYER 150 "$NP4" $H "$OUT/exp15.toks" 1) || fail hid-6 "h15 (hidden_from 150, inside chunk 2): $r15"
cmp -s -n $((4 * n15 * H)) -i "$((32 + 4 * n15)):$((32 + 4 * n14 + 150 * H * 4))" "$OUT/h15.bhid" "$OUT/h14.bhid" || fail hid-6 "rows of hidden_from 150 differ from rows 150.. of the full p4 dump (chunk offset)"
head -c 32 "$OUT/h11.bhid" | od -An -tx1 -w32 > "$OUT/h11.header.hex"
ok hid-6 "header, size 32+4n+4nH, tok[r] = fed ids: h11 $r, h14 $r14; hidden_from 5 and 150 are byte slices of the full dumps; hid line rows $n11"
# (5b) BARO_HID=1 without the field = the same ids as without the env
for i in 1 2 3; do [ "$(toks_of "$OUT/hid.out" $((20 + i)))" = "$(toks_of "$OUT/new.out" $i)" ] || fail hid-5 "p$i: BARO_HID=1 without the field changed the ids"; done
[ "$(toks_of "$OUT/hid.out" 24)" = "$(toks_of "$OUT/new.out" 5)" ] || fail hid-5 "p5: BARO_HID=1 without the field changed the ids"
[ "$(toks_of "$OUT/hid.out" 37)" = "$(toks_of "$OUT/new.out" 1)" ] || fail hid-5 "p1 differs after the hid error requests"
ok hid-5 "inert flag both ways: BARO_HID=1 without the field = same ids as the env unset on p1 p2 p3 p5; the field without BARO_HID=1 = error line (hid-5a)"
# request-level errors, engine alive
chk_err() { err_has "$OUT/hid.out" "$1" "$2" || fail hid-errors "request $1 should answer an error line holding '$2', got: $(grep -E "^\{\"id\":$1,(error|done)" "$OUT/hid.out" | head -n 1 | cut -c1-200)"; }
chk_err 30 "out of range"
chk_err 31 "absolute path"
chk_err 32 "hidden_file"
chk_err 33 "need hidden_layer"
chk_err 34 "past the last row"
chk_err 35 "not writable"
chk_err 36 "does not combine with embeds"
for id in 30 31 32 33 34 35 36; do [ ! -e "$OUT/h$id.bhid" ] || fail hid-errors "request $id wrote a file despite the error line"; done
ok hid-errors "bad layer, relative file, missing file, field without layer, hidden_from past the last row, unwritable path, hid+embeds: error lines, engine alive (request 37 = p1 ids)"

# ---- 4. hid oracle: BARO_PREFILL_ROWS=0, rows against BARO_DUMP_LAYERS ----------------------------------------------
eng_start oracle "$NEW" BARO_HID=1 BARO_PREFILL_ROWS=0 BARO_DUMP_LAYERS="$OUT/dump.bin"
eng_send "$(req 41 "$P/p1.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/q41.bhid\",\"hidden_from\":0")"
eng_done 41
eng_send "$(req 42 "$P/p1cut6.ids" 1)"
eng_done 42
eng_send "$(req 43 "$P/p1cut12.ids" 1)"
eng_done 43
GQ=$(toks_of "$OUT/oracle.out" 41)
[ "$(echo "$GQ" | wc -w)" -ge 4 ] || fail hid-2 "the oracle request generated only $(echo "$GQ" | wc -w) ids; the generated-position check needs 4 or more"
GPOS=2
{ cat "$P/p1.ids"; echo "$GQ" | tr ' ' '\n' | head -n $((GPOS + 1)); } > "$P/q44.ids"
eng_send "$(req 44 "$P/q44.ids" 1)"
eng_done 44
eng_send "$(req 45 "$P/p4.ids" 16000 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/q45.bhid\",\"hidden_from\":0")"
eng_done 45
eng_stop
NQ=$(( NP1 + $(echo "$GQ" | wc -w) - 1 ))
echo "$(fedtok "$P/p1.ids" "$GQ" 0 "$NQ")" > "$OUT/expq.toks"
rq=$(bhid_check "$OUT/q41.bhid" $LAYER 0 "$NP1" $H "$OUT/expq.toks" 0) || fail hid-2 "q41: $rq"
POSG=$(( NP1 + GPOS ))
# blocks of the dump file: request 41 = block 0 (position NP1-1), 42 = block 1 (position 5), 43 = block 2 (position 11), 44 = block 3 (position NP1+GPOS), 45 = block 4 (position NP4-1)
r2=$(bhid_vs_dump "$OUT/q41.bhid" "$OUT/dump.bin" $LAYER $H 32 "$((NP1 - 1)):0 5:1 11:2 $POSG:3") || fail hid-2 "$r2"
r2b=$(bhid_vs_dump "$OUT/q45.bhid" "$OUT/dump.bin" $LAYER $H 32 "$((NP4 - 1)):4") || fail hid-2 "p4: $r2b"
[ "$(stat -c %s "$OUT/dump.bin")" = $((5 * 32 * H * 4)) ] || fail hid-2 "dump.bin holds $(stat -c %s "$OUT/dump.bin") bytes, expected 5 blocks of 32 x $H f32"
ok hid-2 "BARO_PREFILL_ROWS=0: row of position $((NP1 - 1)) (last prompt), 5 and 11 (cut prompts), $POSG (generated, prompt + $((GPOS + 1)) generated ids) and p4 position $((NP4 - 1)) equal bytes [L*H*4,(L+1)*H*4) of BARO_DUMP_LAYERS blocks 0 to 4; flags 0"

# ---- 5. hid, served path numbers (chunked prefill vs one-position rows) ----------------------------------------------
NCH=$(( NP4 - 2 ))
s3=$(rowstats "$OUT/h14.bhid" "$OUT/q45.bhid" 0 "$NCH") || fail hid-3 "$s3"
echo "$s3" > "$OUT/hid3.stats"
med=$(sed -n 's/^MED \([0-9.]*\) MINCOS.*/\1/p' <<< "$s3")
mincos=$(sed -n 's/^MED [0-9.]* MINCOS \([0-9.]*\)$/\1/p' <<< "$s3")
python3 -I -c "import sys; sys.exit(0 if float('$med') <= 0.01 and float('$mincos') >= 0.99 else 1)" || fail hid-3 "chunked-prefill rows against one-position rows: median rel L2 $med (bar 0.01), min cosine $mincos (bar 0.99)"
sflag=$(od -An -tu4 -j28 -N4 "$OUT/h14.bhid" | tr -d ' ')
oflag=$(od -An -tu4 -j28 -N4 "$OUT/q45.bhid" | tr -d ' ')
[ "$sflag" = 1 ] && [ "$oflag" = 0 ] || fail hid-3 "flag bit 0: served $sflag (want 1), BARO_PREFILL_ROWS=0 $oflag (want 0)"
ok hid-3 "served path (batched prefill ON, tapped in prefill_rows, flag bit 0 = 1) vs one-position rows over the $NCH chunked positions of p4 (3 chunks): $(head -n 1 <<< "$s3"); expected class median rel L2 about 0.003, cosine at least 0.996 (format-capture.md:58-60)"

# ---- 6. hid against llama.cpp l_out-L --------------------------------------------------------------------------------
PROBE=$T/probe
mkdir -p "$PROBE"
cat > "$PROBE/prompts.txt" <<'TXT'
The lighthouse keeper climbed the spiral stairs every evening to light the great lamp before the storm arrived.
In a small workshop near the river, an old clockmaker repaired a pocket watch that had stopped on a rainy Tuesday.
Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen inside the chloroplasts of plant cells.
TXT
mapfile -t PLINES < "$PROBE/prompts.txt"
for i in "${!PLINES[@]}"; do
  printf '%s' "${PLINES[$i]}" > "$PROBE/pl$i.txt"
  "$BT" encode "$PROBE/pl$i.txt" "$GGUF" > "$PROBE/pl$i.ids" 2> "$PROBE/pl$i.err" || fail hid-4 "tokenize prompt $i"
done
ldump_run "$GGUF" $LAYER "$PROBE/llama-dump" "$PROBE"/pl0.ids "$PROBE"/pl1.ids "$PROBE"/pl2.ids || fail hid-4 "llama.cpp dump: $(tail -n 2 "$PROBE/llama-dump.log")"
eng_start probe "$NEW" BARO_HID=1
for i in "${!PLINES[@]}"; do
  eng_send "$(req $((50 + i)) "$PROBE/pl$i.ids" 1 "\"hidden_layer\":$LAYER,\"hidden_file\":\"$OUT/probe$i.bhid\",\"hidden_from\":0")"
  eng_done $((50 + i))
done
eng_stop
mkdir -p "$OUT/ours-dump"
python3 -I - "$OUT" "$PROBE" "$LAYER" "$H" "${#PLINES[@]}" <<'EOF' > "$OUT/hid4.stats" || fail hid-4 "$(cat "$OUT/hid4.stats")"
import struct, sys
import numpy as np
out, probe, layer, h, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ents = []
for line in open(probe + '/llama-dump/index.txt'):
    p = line.split()
    if len(p) >= 4 and p[0] == 'l_out-%d' % layer:
        ents.append((int(p[-2]), int(p[-1])))
if len(ents) != n: print('llama.cpp dump holds %d l_out-%d occurrences, expected %d' % (len(ents), layer, n)); sys.exit(1)
ldata = open(probe + '/llama-dump/data.bin', 'rb').read()
coss, offs, idx = [], 0, []
payload = b''
for i in range(n):
    b = open('%s/probe%d.bhid' % (out, i), 'rb').read()
    nr, hh = struct.unpack('<II', b[8:16])
    ours = np.frombuffer(b, dtype='<f4', offset=32 + 4 * nr).reshape(nr, hh).astype(np.float64)
    o, ne = ents[i]
    if ne != nr * h: print('prompt %d: llama.cpp has %d rows, ours %d (token counts differ)' % (i, ne // h, nr)); sys.exit(1)
    ref = np.frombuffer(ldata, dtype='<f4', count=ne, offset=o).reshape(nr, h).astype(np.float64)
    c = (ours * ref).sum(1) / (np.linalg.norm(ours, axis=1) * np.linalg.norm(ref, axis=1))
    coss.append(c)
    idx.append('l_out-%d f32 %d %d' % (layer, len(payload) // 4, nr * h))
    payload += b[32 + 4 * nr:]
open(out + '/ours-dump/data.bin', 'wb').write(payload)
open(out + '/ours-dump/index.txt', 'w').write('\n'.join(idx) + '\n')
allc = np.concatenate(coss)
print('prompts=%d rows=%d mean_cos=%.6f min_cos=%.6f per_prompt_mean=%s' % (n, len(allc), allc.mean(), allc.min(), ','.join('%.5f' % c.mean() for c in coss)))
print('MEAN %.8f' % allc.mean())
EOF
mean=$(sed -n 's/^MEAN //p' "$OUT/hid4.stats")
python3 -I -c "import sys; sys.exit(0 if float('$mean') >= 0.99 else 1)" || fail hid-4 "mean cosine against llama.cpp l_out-$LAYER is $mean (bar 0.99): $(head -n 1 "$OUT/hid4.stats")"
ok hid-4 "served rows vs llama.cpp l_out-$LAYER (CPU llama.cpp 956591f via the private ldump on our token ids, 3 plain prompts): $(head -n 1 "$OUT/hid4.stats"); bar mean cosine 0.99 (hidden-probe sim needs l_out-0 to l_out-31 of both dumps and prints CKA, so it is not used here)"

# ---- 7. spark embeds: equality, reverse arm, error lines -------------------------------------------------------------
eng_start emb "$NEW" BARO_PREFILL_ROWS=0
eng_send "$(req 61 "$P/p1.ids" 16000)"
eng_done 61
eng_send "$(req 62 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/a.bemb\"],\"embeds_pad\":$PADID")"
eng_done 62
eng_send "$(req 63 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/b.bemb\"],\"embeds_pad\":$PADID")"
eng_done 63
eng_send "$(req 64 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/c-width.bemb\"],\"embeds_pad\":$PADID")"
eng_done 64
eng_send "$(req 65 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/d-count.bemb\"],\"embeds_pad\":$PADID")"
eng_done 65
eng_send "$(req 66 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/a.bemb\"]")"
eng_done 66
eng_send "$(req 67 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/e-npos.bemb\"],\"embeds_pad\":$PADID")"
eng_done 67
eng_send "$(req 68 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/nofile.bemb\"],\"embeds_pad\":$PADID")"
eng_done 68
eng_send "$(req 69 "$P/p1pad2.ids" 16000 "\"embeds\":[\"$OUT/a.bemb\"],\"embeds_pad\":$PADID")"
eng_done 69
eng_send "$(req 70 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/a.bemb\",\"$OUT/b.bemb\"],\"embeds_pad\":$PADID")"
eng_done 70
eng_send "$(req 71 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/f-magic.bemb\"],\"embeds_pad\":$PADID")"
eng_done 71
eng_send "$(req 72 "$P/p1pad.ids" 16000 "\"embeds_pad\":$PADID")"
eng_done 72
eng_send "$(req 73 "$P/p1pad.ids" 16000 "\"embeds\":[\"$OUT/a.bemb\"],\"embeds_pad\":$PADID")"
eng_done 73
eng_stop
EA=$(toks_of "$OUT/emb.out" 61)
EB=$(toks_of "$OUT/emb.out" 62)
EC=$(toks_of "$OUT/emb.out" 63)
ED=$(toks_of "$OUT/emb.out" 73)
[ -n "$EA" ] || fail embeds "the plain arm produced no ids"
[ "$EA" = "$EB" ] || fail embeds "a .bemb of the model's own rows of tokens ${TA[*]} gave other ids than the plain prompt (plain: $EA | soft: $EB)"
[ "$EA" != "$EC" ] || fail embeds-reverse "a .bemb of the rows of ${TB[*]} gave the same ids as the plain prompt: the soft rows are inert"
[ "$EB" = "$ED" ] || fail embeds "the same soft request after the error requests gave other ids: state leaked"
ok embeds "soft prefix equality: ids with a.bemb over a run of $PADID = ids of the plain prompt ($(echo "$EA" | wc -w) ids); reverse arm b.bemb differs ($(echo "$EC" | wc -w) ids); repeat after 9 error requests equal"
echoerr() { grep -E "^\{\"id\":$1,\"error\"" "$OUT/emb.out" | head -n 1 | cut -c1-160; }
chk_emb() { err_has "$OUT/emb.out" "$1" "$2" || fail embeds-errors "request $1 should answer an error line holding '$2', got: $(grep -E "^\{\"id\":$1,(error|done)" "$OUT/emb.out" | head -n 1 | cut -c1-200)"; }
chk_emb 64 "width 4095"
chk_emb 65 "5 rows"
chk_emb 66 "embeds_pad"
chk_emb 67 "n_pos 7"
chk_emb 68 "embeds:"
chk_emb 69 "more embeds_pad runs"
chk_emb 70 "2 files"
chk_emb 71 "not a BEMB"
chk_emb 72 "embeds_pad needs embeds"
ok embeds-errors "wrong n_embd, wrong count, missing embeds_pad, n_pos != n_tok, missing file, too few files, too many files, bad magic, pad without embeds: all error lines, engine alive: $(echoerr 64 | cut -c1-90)"

# ---- 8. install the engine the llama31-8b member file reads (atomic rename), then one hand request ----------------------
if [ "${X2B_NO_INSTALL:-0}" = 1 ]; then
  unv install "X2B_NO_INSTALL=1"
else
  cp "$NEW" "$XF/engine.new.$$"
  chmod 755 "$XF/engine.new.$$"
  mv -f "$XF/engine.new.$$" "$XF/engine"
  [ "$(sha256sum < "$XF/engine")" = "$(sha256sum < "$NEW")" ] || fail install "$XF/engine is not the checked engine"
  eng_start inst "$XF/engine" BARO_HID=1
  eng_send "$(req 81 "$P/p1.ids" 16000 "\"hidden_layer\":30,\"hidden_file\":\"$OUT/inst.bhid\",\"hidden_from\":0")"
  eng_done 81
  eng_stop
  hl=$(line_of "$OUT/inst.out" 81 '"hid":')
  [ -n "$hl" ] || fail install "the installed engine answered no hid line"
  nrows=$(sed -n 's/.*"rows":\([0-9]*\).*/\1/p' <<< "$hl")
  fsize=$(stat -c %s "$OUT/inst.bhid")
  [ "$nrows" = $(( (fsize - 32) / (4 + 4 * H) )) ] || fail install "rows $nrows != (file size $fsize - 32) / (4 + 4*$H)"
  ok install "installed $XF/engine (sha256 $(sha256sum < "$XF/engine" | cut -c1-16)); a request with hidden_layer 30 returned $hl, rows = (file size $fsize - 32) / (4 + 4*$H) = $nrows"
fi
cp "$OUT/h11.header.hex" "$RC/h11.header.hex"

# ---- 9. Gemma-4-E2B ---------------------------------------------------------------------------------------------------
if [ "${X2B_GEMMA:-1}" = 0 ]; then
  unv gemma "X2B_GEMMA=0"
else
  GP=$OUT/gprompts
  mkdir -p "$GP"
  gchat() { printf '<|turn>user\n%s<turn|>\n<|turn>model\n' "$1" > "$GP/$2.txt"; "$BT" encode "$GP/$2.txt" "$GGGUF" > "$GP/$2.ids" 2> "$GP/$2.err" || fail gemma-tokenize "$2: $(head -c 200 "$GP/$2.err")"; }
  gchat "Name three primary colors in one short sentence." g1
  gchat "What is 17 times 3? Answer with the number only." g2
  [ "$(head -n 1 "$GP/g1.ids")" = 2 ] || fail gemma-tokenize "g1 does not start with the BOS id 2"
  GNP=$(wc -l < "$GP/g1.ids")
  ENG_PACK=$GPACK
  ENG_NEED=11500
  GSTOP='[[106],[1]]'
  greq() { STOPS=$GSTOP req "$@"; }
  echo "GPU: Gemma sessions plain, hid, oracle: about 3 x 60 s, run alone"
  eng_start g0 "$GNEW"
  eng_send "$(greq 1 "$GP/g1.ids" 16000)"
  eng_done 1
  eng_send "$(greq 2 "$GP/g1.ids" 16000 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"$OUT/gx.bhid\"")"
  eng_done 2
  eng_stop
  [ -n "$(toks_of "$OUT/g0.out" 1)" ] || fail gemma-hid "the plain Gemma request produced no ids"
  err_has "$OUT/g0.out" 2 "BARO_HID=1" || fail gemma-hid-5 "a hidden_layer request on a Gemma engine without BARO_HID=1 did not answer the error line"
  eng_start g1 "$GNEW" BARO_HID=1
  eng_send "$(greq 11 "$GP/g1.ids" 16000 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"$OUT/g11.bhid\",\"hidden_from\":0")"
  eng_done 11
  eng_send "$(greq 12 "$GP/g1.ids" 16000 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"$OUT/g12.bhid\",\"hidden_from\":0")"
  eng_done 12
  eng_send "$(greq 13 "$GP/g1.ids" 16000 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"$OUT/g13.bhid\",\"hidden_from\":4")"
  eng_done 13
  eng_send "$(greq 14 "$GP/g1.ids" 16000)"
  eng_done 14
  eng_send "$(greq 15 "$GP/g1.ids" 16000 "\"hidden_layer\":99,\"hidden_file\":\"$OUT/g15.bhid\"")"
  eng_done 15
  eng_send "$(greq 16 "$GP/g1.ids" 16000 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"rel.bhid\"")"
  eng_done 16
  eng_stop
  GG11=$(toks_of "$OUT/g1.out" 11)
  [ "$(sha256sum < "$OUT/g11.bhid")" = "$(sha256sum < "$OUT/g12.bhid")" ] || fail gemma-hid-1 "the same request twice gave two sha256 values"
  ok gemma-hid-1 "determinism: g11 = g12 sha256 $(sha256sum < "$OUT/g11.bhid" | cut -c1-16), $(stat -c %s "$OUT/g11.bhid") bytes"
  [ "$GG11" = "$(toks_of "$OUT/g0.out" 1)" ] && [ "$GG11" = "$(toks_of "$OUT/g1.out" 14)" ] || fail gemma-hid-5 "BARO_HID=1 changed the ids of the plain request"
  ok gemma-hid-5 "inert flag both ways: BARO_HID=1 without the field = same ids as the env unset ($(echo "$GG11" | wc -w) ids); the field without BARO_HID=1 = error line"
  gn=$(( GNP + $(echo "$GG11" | wc -w) - 1 ))
  echo "$(fedtok "$GP/g1.ids" "$GG11" 0 "$gn")" > "$OUT/gexp.toks"
  gr=$(bhid_check "$OUT/g11.bhid" $GLAYER 0 "$GNP" $GH "$OUT/gexp.toks" 0) || fail gemma-hid-6 "g11: $gr"
  [ "$(hid_rows_of "$OUT/g1.out" 11)" = "$gn" ] || fail gemma-hid-6 "hid line rows $(hid_rows_of "$OUT/g1.out" 11) != $gn"
  gn13=$(( gn - 4 ))
  echo "$(fedtok "$GP/g1.ids" "$GG11" 4 "$gn13")" > "$OUT/gexp13.toks"
  bhid_check "$OUT/g13.bhid" $GLAYER 4 "$GNP" $GH "$OUT/gexp13.toks" 0 > /dev/null || fail gemma-hid-6 "g13 (hidden_from 4)"
  cmp -s -n $((4 * gn13 * GH)) -i "$((32 + 4 * gn13)):$((32 + 4 * gn + 4 * GH * 4))" "$OUT/g13.bhid" "$OUT/g11.bhid" || fail gemma-hid-6 "rows of hidden_from 4 differ from rows 4.. of the full dump"
  err_has "$OUT/g1.out" 15 "out of range" || fail gemma-hid-errors "bad layer: $(grep -E '^\{"id":15' "$OUT/g1.out" | head -n 1)"
  err_has "$OUT/g1.out" 16 "absolute path" || fail gemma-hid-errors "relative file: $(grep -E '^\{"id":16' "$OUT/g1.out" | head -n 1)"
  ok gemma-hid-6 "header, size, tok[r] = fed ids: g11 $gr; hid line rows $gn; hidden_from 4 is a byte slice; bad layer and relative file answer error lines"
  # (2) oracle: one-shot run on prompt + the generated ids, BARO_DUMP_DIR l_out-L rows of every position
  { cat "$GP/g1.ids"; echo "$GG11" | tr ' ' '\n' | head -n $(( $(echo "$GG11" | wc -w) - 1 )); } > "$GP/gq.ids"
  GQN=$(wc -l < "$GP/gq.ids")
  [ "$GQN" = "$gn" ] || fail gemma-hid-2 "oracle prompt has $GQN ids, the dump has $gn rows"
  mkdir -p "$OUT/gdump"
  env BARO_PACK="$GPACK" BARO_PROMPT="$GP/gq.ids" BARO_GEN=1 BARO_DUMP_DIR="$OUT/gdump" MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 "$GNEW" > "$OUT/goracle.out" 2> "$OUT/goracle.err" || fail gemma-hid-2 "one-shot oracle run: $(tail -c 300 "$OUT/goracle.err")"
  python3 -I - "$OUT" "$GLAYER" "$GH" "$gn" <<'EOF' || fail gemma-hid-2 "rows differ from BARO_DUMP_DIR l_out-$GLAYER"
import struct, sys
out, layer, h, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
idx = [l.split() for l in open(out + '/gdump/index.txt')]
e = [x for x in idx if x[0] == 'l_out-%d' % layer][0]
off, ne = int(e[2]), int(e[3])
assert ne == n * h, 'dump holds %d floats, expected %d' % (ne, n * h)
dump = open(out + '/gdump/data.bin', 'rb').read()[off:off + ne * 4]
b = open(out + '/g11.bhid', 'rb').read()
rows = b[32 + 4 * n:]
assert len(rows) == len(dump), 'row bytes %d vs dump bytes %d' % (len(rows), len(dump))
bad = [p for p in range(n) if rows[p * h * 4:(p + 1) * h * 4] != dump[p * h * 4:(p + 1) * h * 4]]
if bad: print('positions differ: %s' % bad[:10]); sys.exit(1)
print('all %d rows equal' % n)
EOF
  ok gemma-hid-2 "all $gn rows of g11 (prompt $GNP + generated positions, incl. $(( gn - GNP )) generated) equal BARO_DUMP_DIR l_out-$GLAYER of a one-shot run on prompt + generated ids"
  # (4) llama.cpp: its gemma4 graph keeps only the last row from layer 15 on (l_out-20 holds 1 row), so all rows are compared at layer GCMP
  # below that point and the last row only at GLAYER
  GCMP=10
  for i in "${!PLINES[@]}"; do
    "$BT" encode "$PROBE/pl$i.txt" "$GGGUF" > "$PROBE/gl$i.ids" 2> "$PROBE/gl$i.err" || fail gemma-hid-4 "tokenize prompt $i"
  done
  GLL=ok
  ldump_run "$GGGUF" $GCMP "$PROBE/gemma-dump$GCMP" "$PROBE"/gl0.ids "$PROBE"/gl1.ids "$PROBE"/gl2.ids || GLL="llama.cpp could not dump $GGGUF: $(tail -n 1 "$PROBE/gemma-dump$GCMP.log" | cut -c1-160)"
  if [ "$GLL" = ok ]; then ldump_run "$GGGUF" $GLAYER "$PROBE/gemma-dump$GLAYER" "$PROBE"/gl0.ids "$PROBE"/gl1.ids "$PROBE"/gl2.ids || GLL="llama.cpp could not dump layer $GLAYER: $(tail -n 1 "$PROBE/gemma-dump$GLAYER.log" | cut -c1-160)"; fi
  if [ "$GLL" != ok ]; then
    unv gemma-hid-4 "$GLL"
  else
    eng_start g2 "$GNEW" BARO_HID=1
    for i in "${!PLINES[@]}"; do
      eng_send "$(greq $((50 + 2 * i)) "$PROBE/gl$i.ids" 1 "\"hidden_layer\":$GCMP,\"hidden_file\":\"$OUT/gprobe${GCMP}_$i.bhid\",\"hidden_from\":0")"
      eng_done $((50 + 2 * i))
      eng_send "$(greq $((51 + 2 * i)) "$PROBE/gl$i.ids" 1 "\"hidden_layer\":$GLAYER,\"hidden_file\":\"$OUT/gprobe${GLAYER}_$i.bhid\",\"hidden_from\":0")"
      eng_done $((51 + 2 * i))
    done
    eng_stop
    s10=$(cos_llama "$PROBE/gemma-dump$GCMP" "$OUT/gprobe${GCMP}_" $GCMP $GH ${#PLINES[@]} all) || fail gemma-hid-4 "layer $GCMP: $s10"
    s20=$(cos_llama "$PROBE/gemma-dump$GLAYER" "$OUT/gprobe${GLAYER}_" $GLAYER $GH ${#PLINES[@]} last) || fail gemma-hid-4 "layer $GLAYER: $s20"
    { echo "layer $GCMP all rows: $(head -n 1 <<< "$s10")"; echo "layer $GLAYER last row: $(head -n 1 <<< "$s20")"; } > "$OUT/gemma4.stats"
    m10=$(sed -n 's/^MEAN //p' <<< "$s10")
    m20=$(sed -n 's/^MEAN //p' <<< "$s20")
    python3 -I -c "import sys; sys.exit(0 if float('$m10') >= 0.99 and float('$m20') >= 0.99 else 1)" || fail gemma-hid-4 "mean cosine against llama.cpp: layer $GCMP all rows $m10, layer $GLAYER last row $m20 (bar 0.99)"
    ok gemma-hid-4 "vs llama.cpp 956591f (CPU, our ids): $(tr '\n' ';' < "$OUT/gemma4.stats"); bar mean cosine 0.99"
  fi
fi

# ---- receipts ----------------------------------------------------------------------------------------------------------
for f in SUMMARY.txt vram.txt hid3.stats hid4.stats gemma4.stats; do
  if [ -f "$OUT/$f" ]; then cp "$OUT/$f" "$RC/$f"; fi
done
{
  echo "date $(date -Is)"
  echo "commit $(git rev-parse --short HEAD)"
  echo "spark.mojo sha256 $(sha256sum < serve/spark.mojo | cut -d' ' -f1)"
  echo "gemma4.mojo sha256 $(sha256sum < serve/gemma4.mojo | cut -d' ' -f1)"
  echo "new engine sha256 $(sha256sum < "$NEW" | cut -d' ' -f1)"
  echo "base engine sha256 $(sha256sum < "$BASE") (built from git e607b7b:serve/spark.mojo)"
  echo "pack sha256 $have_sha"
  echo "build defines $SPARK_DEFS"
} > "$RC/arms.txt"
echo "ALL DONE: $(grep -c '^PASS' "$SUMMARY") PASS, $(grep -c '^UNVERIFIED' "$SUMMARY") UNVERIFIED"
