#!/usr/bin/env bash
# x2-engine-check.sh: docs/design/xfuse.md 4.4, checks 1 to 6, for the layer-L hidden dump of serve/engine.mojo on the
# Ornith-1.5-9B kq pack at BARO_TMAX 16384. One gpu-wait job: run it as
#   gpu-wait run --timeout 1200 --vram 12 --mem 24 -- bash -c "cd REPO && bash bench/xfuse/x2-engine-check.sh"
# or directly, then it re-execs itself under gpu-wait.
# Env: X2_ENGINE (engine with the dump), X2_BASE (the same source without it), X2_PACK, X2_GGUF, X2_LAYERS (default "30 15").
# Build both engines first: mojo build serve/engine.mojo -I . -I kernels -I serve -D BARO_YARN=0 (BASE from the commit before the dump).
# Check 4 reference: llama.cpp CPU through miniagi/xfuse/xdump.cpp (hidden-probe-dump writes nothing on the current llama.cpp build).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
T3=$HERE/.work/xfuse/t3
ENG=${X2_ENGINE:-$T3/engine-hid}
BASE=${X2_BASE:-$T3/engine-base}
PACK=${X2_PACK:-$HOME/.cache/baro/ornith-1.5-9b/packs/kq}
GGUF=${X2_GGUF:-$HOME/Models/ornith-1.5-9b-q4_K_M/Ornith-1.5-9B-Q4_K_M-BARO-38e5113.gguf}
LAYERS=${X2_LAYERS:-"30 15"}
WORK=$T3/check
REF=$T3/xref
XD=$T3/xdump
RCPT=$HERE/exchange/receipts/xfuse/t3
H=4096
NPROMPT=117
PROMPT_IDS="760 324 55965 51624 42942 279 39740 30129 1396 11129 506 89687 11 14885 264 70676 11 264 28868 428 314 3565 14799 321 264 22962 35935 13 5369 279 1844 17507 551 1362 1436 279 1248 19177 1387 12615 11 279 19340 30592 13064 799 539 799 11 321 279 1118 9467 888 279 1724 9117 13 1216 13332 279 9662 11 279 74611 321 279 22437 11 1179 12647 279 2172 27056 321 14936 1141 22690 22424 3808 279 2919 13 52391 279 1433 3749 799 777 1500 883 279 29262 5883 421 557 19484 303 494 279 9897 11 748 3165 279 1727 11316 314 780 4202 321 2426 424 13983 321 2716 13"
PROMPT_TEXT="The lighthouse keeper climbed the spiral stairs every evening at dusk, carrying a lantern, a thermos of black tea and a worn notebook. From the top gallery he could see the long grey breakwater, the fishing boats returning one by one, and the first stars over the open sea. He logged the wind, the swell and the visibility, then lit the great lamp and watched its beam sweep across the water. Tonight the log needs one more line about the fog bank that was rolling in from the north, so write the next sentence of his entry and keep it plain and short."

fail() { echo "FAIL $1: $2" >&2; exit 1; }
say() { echo "$*" | tee -a "$WORK/summary.txt"; }

INJOB=$(env | grep -c '^GPU_WAIT' || true)
if [ -z "${X2_IN_JOB:-}" ] && [ "$INJOB" = 0 ]; then
  exec gpu-wait run --timeout 1200 --vram 12 --mem 24 --label x2-engine-check -- env X2_IN_JOB=1 bash "$HERE/bench/xfuse/x2-engine-check.sh"
fi

for f in "$ENG" "$BASE" "$PACK/pack.bin" "$GGUF"; do [ -e "$f" ] || fail setup "missing $f"; done
for s in engine harness window registry; do
  [ "$ENG" -nt "$HERE/serve/$s.mojo" ] || fail setup "$ENG is older than serve/$s.mojo: rebuild it"
done
set -- $PROMPT_IDS
[ "$#" = "$NPROMPT" ] || fail setup "prompt has $# ids, expected $NPROMPT"
rm -rf "$WORK"; mkdir -p "$WORK" "$RCPT" "$REF"
echo "x2-engine-check: engines $ENG $BASE, pack $PACK, layers $LAYERS; 7 engine loads" | tee "$WORK/summary.txt"
sha256sum "$ENG" "$BASE" "$PACK/identity.json" | tee "$WORK/shas.txt" >> "$WORK/summary.txt"

ids_json() { echo "${PROMPT_IDS// /,}"; }
tokens_of() { sed -n "s/^{\"id\":$2,\"tok\":\([0-9]*\)}.*/\1/p" "$1" | tr '\n' ' ' | sed 's/ $//'; }
word_at() { od -An -t u4 -v -j $((4 * $2)) -N 4 "$1" | tr -d ' '; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
f32_lines() { od -An -v -t f4 -w4 | tr -d ' '; }
bhid_raw() { local n; n=$(word_at "$1" 2); tail -c +$((32 + 4 * n + 1 + $2 * H * 4)) "$1" | head -c $(($3 * H * 4)); }
# stats FILE REFFILE COUNT: the first COUNT rows of FILE against REFFILE (both .bhid): "median_rel_L2 min_cos mean_cos rows"
stats() {
  paste <(bhid_raw "$1" 0 "$3" | f32_lines) <(bhid_raw "$2" 0 "$3" | f32_lines) | awk -v H=$H '
    { a = $1 + 0; b = $2 + 0; dot += a * b; na += a * a; nb += b * b; dd += (a - b) * (a - b)
      if (NR % H == 0) { r++; cs[r] = dot / sqrt(na * nb); rel[r] = sqrt(dd / nb); mc += cs[r]; dot = na = nb = dd = 0 } }
    END { n = asort(rel, s); mn = 2; for (i = 1; i <= r; i++) if (cs[i] < mn) mn = cs[i]; printf "%.6f %.6f %.6f %d\n", s[int((n + 1) / 2)], mn, mc / r, r }'
}

req() { # id [extra json fields]
  printf '{"id":%s,"n":16000,"prompt":[%s],"spec":false,"stop":%s%s}\n' "$1" "${REQ_IDS:-$(ids_json)}" "${STOPJSON:-[[$STOP]]}" "${2:-}"
}
# the long arm: the prompt text repeated 12 times as llama.cpp tokenises it (about 1390 positions, two prefill chunks), stops at the first of . , newline or EOS
LONG_SHA=$(printf '%s' "$PROMPT_TEXT" | sha256sum | cut -c1-16)
if [ ! -x "$XD" ] || [ "$XD" -ot "$HERE/miniagi/xfuse/xdump.cpp" ]; then
  LL=$HOME/Projects/imports/llama.cpp
  g++ -O2 -std=c++17 "$HERE/miniagi/xfuse/xdump.cpp" -I $LL/include -I $LL/ggml/include -L $LL/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LL/build/bin -o "$XD" || fail setup "xdump build failed"
fi
ensure_xdump() { # LAYER TEXTFILE OUTDIR
  GPU_CPU_ALLOW=1 gpu-wait run --room cpu --cores 8 --mem 16 --timeout 1500 --label x2-xdump -- env HIP_VISIBLE_DEVICES=-1 "$XD" "$GGUF" "$1" "$2" "$3" 8 > "$WORK/xdump-$(basename "$3").log" 2>&1 || fail "check 4" "xdump layer $1 failed: $(tail -c 300 "$WORK/xdump-$(basename "$3").log" | tr '\n' ' ')"
}
make_long() {
  local t=""; for _ in $(seq 12); do t+="$PROMPT_TEXT"; done
  printf '%s\n' "$t" > "$WORK/long.txt"
  if [ ! -s "$REF/long30/p0.bhid" ] || [ "$(cat "$REF/long30/text.sha" 2>/dev/null)" != "$LONG_SHA" ]; then
    rm -rf "$REF/long30"; mkdir -p "$REF/long30"
    ensure_xdump 30 "$WORK/long.txt" "$REF/long30"
    echo "$LONG_SHA" > "$REF/long30/text.sha"
  fi
  LONG_IDS=$(tr -d '\n' < "$REF/long30/p0.ids")
  NLONG=$(echo "$LONG_IDS" | wc -w)
  [ "$NLONG" -ge 1100 ] || fail setup "the long prompt has $NLONG ids, a second prefill chunk needs more than 1024"
}
lreq() { REQ_IDS=${LONG_IDS// /,} STOPJSON='[[13],[11],[198],[271],[248046]]' req "$1" ",\"hidden_layer\":$2,\"hidden_file\":\"$3\",\"hidden_from\":0"; }
hreq() { req "$1" ",\"hidden_layer\":$2,\"hidden_file\":\"$3\",\"hidden_from\":${4:-0}"; }

# run NAME ENGINE REQFILE [K=V ...]: one served engine fed from REQFILE; the arm parameters are read back from its output
run() {
  local name=$1 eng=$2 reqs=$3 tm nd nz; shift 3
  env BARO_SERVE=1 BARO_PACK="$PACK" BARO_TMAX=16384 BARO_SPEC=0 "$@" "$eng" < "$reqs" > "$WORK/$name.out" 2> "$WORK/$name.err" || fail "run $name" "engine exit $? ($(tail -c 300 "$WORK/$name.err" | tr '\n' ' '))"
  tm=$(sed -n 's/^{"ready":true,"tmax":\([0-9]*\).*/\1/p' "$WORK/$name.out")
  [ "${tm:-0}" -ge 16384 ] || fail "run $name" "ready tmax '${tm:-none}' is under 16384"
  nd=$(grep -c '"done":true' "$WORK/$name.out" || true)
  nz=$(grep '"done":true' "$WORK/$name.out" | grep -c '"fail":0' || true)
  [ "$nd" -gt 0 ] && [ "$nd" = "$nz" ] || fail "run $name" "done lines $nd, with fail word 0: $nz"
  echo "$name: tmax=$tm done=$nd fail0=$nz $(grep -m1 '^BARO_HID:' "$WORK/$name.out") | $(grep -m1 '^BARO_PREFILL:' "$WORK/$name.out") | $(grep -m1 '^BARO_SPEC:' "$WORK/$name.out") | $(grep -m1 '^path:' "$WORK/$name.out")" | tee -a "$WORK/readback.txt"
}
expect_arm() { # NAME HID PREFILL
  grep -q "^BARO_HID: $2" "$WORK/$1.out" || fail "arm $1" "BARO_HID read-back is not $2"
  grep -q "^BARO_PREFILL: $3" "$WORK/$1.out" || fail "arm $1" "BARO_PREFILL read-back is not $3"
}

# ---------- oracle: the unmodified engine's own host dump, one position per step ----------
printf '%s\n' "$PROMPT_IDS" > "$WORK/prompt-tokens.txt"
printf '%s\n' "$PROMPT_TEXT" > "$WORK/prompt.txt"
env BARO_PACK="$PACK" BARO_TMAX=16384 BARO_SPEC=0 BARO_MEGA=0 BARO_PREFILL=0 BARO_REPLAY_M=1 BARO_DUMP="$WORK/dump.bin" BARO_PROMPT="$WORK/prompt-tokens.txt" "$BASE" > "$WORK/oracle.out" 2>&1 || fail oracle "base engine exit $?"
grep -q '^BARO_PREFILL: False' "$WORK/oracle.out" || fail oracle "BARO_PREFILL read-back is not False"
grep -q '^BARO_REPLAY_M: 1' "$WORK/oracle.out" || fail oracle "BARO_REPLAY_M read-back is not 1"
read -r -a GEN <<< "$(sed -n 's/^GENERATED: *//p' "$WORK/oracle.out")"
[ "${#GEN[@]}" -ge 40 ] || fail oracle "only ${#GEN[@]} generated ids"
NDUMP=$(sed -n 's/^dumped \([0-9]*\) tokens x \([0-9]*\) layers.*/\1/p' "$WORK/oracle.out")
NLAY=$(sed -n 's/^dumped \([0-9]*\) tokens x \([0-9]*\) layers.*/\2/p' "$WORK/oracle.out")
[ "$(stat -c %s "$WORK/dump.bin")" = "$((NDUMP * 2 * NLAY * H * 4))" ] || fail oracle "dump size does not match $NDUMP tokens x $NLAY layers"
STOP=""; K=0
for ((i = 12; i < 60; i++)); do
  seen=0; for ((j = 0; j < i; j++)); do if [ "${GEN[$j]}" = "${GEN[$i]}" ]; then seen=1; fi; done
  if [ "$seen" = 0 ]; then STOP=${GEN[$i]}; K=$i; break; fi
done
[ -n "$STOP" ] || fail oracle "no usable stop id among the first 60 generated ids"
WANT_GEN="${GEN[*]:0:$((K + 1))}"
say "oracle: dump $NDUMP tokens x $NLAY layers; stop id $STOP at generated index $K; first $((K + 1)) generated ids: $WANT_GEN"

# ---------- served runs ----------
A30=$WORK/a30.bhid; B30=$WORK/b30.bhid; C30=$WORK/c30.bhid; P30=$WORK/p30.bhid; A15=$WORK/a15.bhid
{
  req 1
  hreq 2 30 "$A30"
  hreq 3 30 "$B30"
  hreq 4 15 "$A15"
  hreq 5 99 "$WORK/bad99.bhid"
  hreq 6 30 "rel.bhid"
  hreq 7 30 "$WORK/past.bhid" 100000
  req 8 ",\"hidden_layer\":30,\"hidden_file\":\"$WORK/emb.bhid\",\"embeds\":[\"/nonexistent.bemb\"]"
  req 9 ",\"hidden_file\":\"$WORK/nolayer.bhid\""
  hreq 10 30 "$P30" 100
  hreq 11 30 "$C30"
  req 12
} > "$WORK/r1.jsonl"
run p1 "$ENG" "$WORK/r1.jsonl" BARO_HID=1
expect_arm p1 True True

{ hreq 1 30 "$WORK/z30.bhid"; hreq 2 15 "$WORK/z15.bhid"; } > "$WORK/r2.jsonl"
run p2 "$ENG" "$WORK/r2.jsonl" BARO_HID=1 BARO_PREFILL=0
expect_arm p2 True False

{ req 1; hreq 2 30 "$WORK/noenv.bhid"; } > "$WORK/r3.jsonl"
run p3 "$ENG" "$WORK/r3.jsonl"
expect_arm p3 False True

req 1 > "$WORK/r4.jsonl"
run p4 "$BASE" "$WORK/r4.jsonl"
grep -q '^BARO_PREFILL: True' "$WORK/p4.out" || fail "arm p4" "BARO_PREFILL read-back is not True"

# the long arm needs prompt + 16000 over 16384: its own pair of engines at BARO_TMAX 20480, batched prefill on and off
make_long; say "long arm: $NLONG prompt ids (llama.cpp tokenisation of the prompt text repeated 12 times)"
lreq 1 30 "$WORK/l30.bhid" > "$WORK/r5.jsonl"; lreq 1 30 "$WORK/zl30.bhid" > "$WORK/r6.jsonl"
run p5 "$ENG" "$WORK/r5.jsonl" BARO_HID=1 BARO_TMAX=20480
expect_arm p5 True True
run p6 "$ENG" "$WORK/r6.jsonl" BARO_HID=1 BARO_PREFILL=0 BARO_TMAX=20480
expect_arm p6 True False

# ---------- check 1: determinism ----------
S_A=$(sha_of "$A30"); S_B=$(sha_of "$B30"); S_C=$(sha_of "$C30")
[ "$S_A" = "$S_B" ] || fail "check 1" "same request twice gives different files ($S_A, $S_B)"
[ "$S_A" = "$S_C" ] || fail "check 1" "the request after the refusals gives a different file ($S_A, $S_C)"
say "PASS check 1: layer 30 request three times (twice in a row, once after five refused requests), sha256 $S_A"

# ---------- check 2: byte equality with the engine's own BARO_DUMP, batched prefill off ----------
Z_IDS=$(tokens_of "$WORK/p2.out" 1)
[ "$(echo "$Z_IDS" | cut -d' ' -f1-$((K + 1)))" = "$WANT_GEN" ] || fail "check 2" "the served request generated other ids than the oracle run: $(echo "$Z_IDS" | cut -c1-120)"
[ "$(echo "$Z_IDS" | wc -w)" = "$((K + 1))" ] || fail "check 2" "the request did not stop at index $K: $(echo "$Z_IDS" | wc -w) ids"
for L in $LAYERS; do
  Z=$WORK/z$L.bhid; n=$(word_at "$Z" 2)
  for ((t = 0; t <= K; t++)); do
    p=$((NPROMPT - 1 + t))
    cmp -s -i $(((t * 2 * NLAY + 2 * L + 1) * H * 4)):$((32 + 4 * n + p * H * 4)) -n $((H * 4)) "$WORK/dump.bin" "$Z" || fail "check 2" "layer $L position $p differs from BARO_DUMP slot $((2 * L + 1)) token $t"
  done
  if cmp -s -i $(((K * 2 * NLAY + 2 * L) * H * 4)):$((32 + 4 * n + (NPROMPT - 1 + K) * H * 4)) -n $((H * 4)) "$WORK/dump.bin" "$Z"; then
    fail "check 2" "control: layer $L row equals BARO_DUMP slot $((2 * L)) (the attention residual) too, the byte test cannot tell the slots apart"
  fi
  say "PASS check 2 (layer $L): $((K + 1)) positions, $((NPROMPT - 1)) to $((NPROMPT - 1 + K)) ($K generated), byte-equal to BARO_DUMP slot $((2 * L + 1)), BARO_PREFILL=0; control: slot $((2 * L)) differs"
done

# ---------- check 3: batched prefill rows against one-position rows ----------
for L in $LAYERS; do
  A=$WORK/a$L.bhid; Z=$WORK/z$L.bhid
  [ "$(word_at "$A" 7)" = 1 ] || fail "check 3" "layer $L: flags bit 0 is not set on the batched-prefill file ($(word_at "$A" 7))"
  [ "$(word_at "$Z" 7)" = 0 ] || fail "check 3" "layer $L: flags is not 0 on the BARO_PREFILL=0 file ($(word_at "$Z" 7))"
  read -r med mn mean rows <<< "$(stats "$A" "$Z" $((NPROMPT - 1)))"
  say "check 3 (layer $L): $rows chunk rows, median rel L2 $med, min cosine $mn, mean cosine $mean, flag bit 0 set"
  awk -v m="$med" -v c="$mn" 'BEGIN { exit !(m <= 0.01 && c >= 0.99) }' || fail "check 3" "layer $L: median rel L2 $med over 0.01 or min cosine $mn under 0.99"
done
[ "$(word_at "$WORK/l30.bhid" 7)" = 1 ] || fail "check 3" "long arm: flags bit 0 is not set"
[ "$(word_at "$WORK/zl30.bhid" 7)" = 0 ] || fail "check 3" "long arm: flags is not 0 with BARO_PREFILL=0"
read -r med mn mean rows <<< "$(stats "$WORK/l30.bhid" "$WORK/zl30.bhid" $((NLONG - 1)))"
say "check 3 (layer 30, long arm, $NLONG-token prompt, chunks of 1024 and $((NLONG - 1 - 1024)) rows): $rows chunk rows, chunk vs one-position rows: median rel L2 $med, min cosine $mn, mean cosine $mean, flag bit 0 set"
read -r lmed lmn lmean lrows <<< "$(stats "$WORK/l30.bhid" "$REF/long30/p0.bhid" $((NLONG - 1)))"
read -r zmed zmn zmean zrows <<< "$(stats "$WORK/zl30.bhid" "$REF/long30/p0.bhid" $((NLONG - 1)))"
say "check 3 long arm against llama.cpp: batched-prefill rows mean cosine $lmean (min $lmn, median rel L2 $lmed); one-position rows mean cosine $zmean (min $zmn, median rel L2 $zmed)"
# bars of the long arm, set before its first run: chunk rows within 0.98 mean cosine of llama.cpp and at most 0.005 farther from it than the one-position rows
awk -v b="$lmean" -v c="$zmean" 'BEGIN { exit !(b >= 0.98 && b >= c - 0.005) }' || fail "check 3" "long arm: batched-prefill rows mean cosine $lmean against llama.cpp (one-position rows $zmean)"
say "PASS check 3: bars (set before the run) median rel L2 <= 0.01, min cosine >= 0.99; spec class median about 0.003, cosine >= 0.996"

# ---------- check 4: against llama.cpp (CPU) ----------
ensure_ref() { # llama.cpp l_out-N rows of the prompt, cached in $REF/LN
  local N=$1
  if [ ! -s "$REF/L$N/p0.bhid" ] || [ "$(tr -d '\n' < "$REF/L$N/p0.ids")" != "$PROMPT_IDS" ]; then
    mkdir -p "$REF/L$N"
    ensure_xdump "$N" "$WORK/prompt.txt" "$REF/L$N"
  fi
  [ "$(tr -d '\n' < "$REF/L$N/p0.ids")" = "$PROMPT_IDS" ] || fail "check 4" "llama.cpp tokenised the prompt to other ids than the engine prompt"
}
for L in $LAYERS; do
  ensure_ref "$L"
  read -r med mn mean rows <<< "$(stats "$WORK/a$L.bhid" "$REF/L$L/p0.bhid" "$NPROMPT")"
  say "check 4 (layer $L, l_out-$L, llama.cpp CPU vs the served path): $rows rows, mean cosine $mean, min cosine $mn, median rel L2 $med"
  awk -v c="$mean" 'BEGIN { exit !(c >= 0.99) }' || fail "check 4" "layer $L: mean cosine $mean under 0.99 (layer convention)"
  # mutant control: the neighbour layers (llama keeps only output rows in the last layer, so l_out-$((NLAY - 1)) is no reference) must fail the same bar
  for N in $((L - 1)) $((L + 1)); do
    [ "$N" -ge 0 ] && [ "$N" -le $((NLAY - 2)) ] || continue
    ensure_ref "$N"
    read -r nmed nmn nmean nrows <<< "$(stats "$WORK/a$L.bhid" "$REF/L$N/p0.bhid" "$NPROMPT")"
    say "check 4 control (engine layer $L vs llama.cpp l_out-$N): mean cosine $nmean, min cosine $nmn, median rel L2 $nmed"
    awk -v c="$nmean" 'BEGIN { exit !(c < 0.99) }' || fail "check 4" "control: engine layer $L against llama.cpp l_out-$N scores $nmean, the bar cannot tell the layer convention"
  done
done
say "PASS check 4: mean cosine of l_out-L rows against llama.cpp at or above 0.99, and the neighbour layers fall under it"

# ---------- check 5: inert-flag guard ----------
T_P1A=$(tokens_of "$WORK/p1.out" 1); T_P1B=$(tokens_of "$WORK/p1.out" 12)
T_P3=$(tokens_of "$WORK/p3.out" 1); T_P4=$(tokens_of "$WORK/p4.out" 1)
[ -n "$T_P4" ] || fail "check 5" "the base engine produced no tokens"
[ "$T_P1A" = "$T_P4" ] || fail "check 5" "BARO_HID=1 plain request ids differ from the base engine"
[ "$T_P1B" = "$T_P4" ] || fail "check 5" "plain request after hidden requests differs from the base engine (slot not reset)"
[ "$T_P3" = "$T_P4" ] || fail "check 5" "engine without BARO_HID differs from the base engine"
ERR2=$(grep '^{"id":2,"error"' "$WORK/p3.out" || true)
[ "$ERR2" = '{"id":2,"error":"hidden_layer needs the engine started with BARO_HID=1"}' ] || fail "check 5" "no BARO_HID: expected the error line, got: ${ERR2:-nothing}"
[ ! -e "$WORK/noenv.bhid" ] || fail "check 5" "a file was written without BARO_HID"
say "PASS check 5: BARO_HID=1 plain ids = base engine ids = no-env ids ($(echo "$T_P4" | wc -w) tokens, before and after hidden requests); field without BARO_HID gives $ERR2"

# refusals of spec 4.1: error lines, engine alive (it served ids 10 to 12 afterwards)
for pair in "5:hidden_layer must be 0..$((NLAY - 1))" "6:hidden_file must be an absolute path" "7:is past the last row" "8:cannot be combined with embeds" "9:hidden_file and hidden_from need hidden_layer"; do
  id=${pair%%:*}; want=${pair#*:}
  line=$(grep "^{\"id\":$id,\"error\"" "$WORK/p1.out" || true)
  case "$line" in *"$want"*) ;; *) fail "refusal $id" "expected '$want', got: ${line:-nothing}" ;; esac
done
for f in bad99 past emb nolayer; do [ ! -e "$WORK/$f.bhid" ] || fail refusal "a refused request wrote $f.bhid"; done
[ ! -e "$WORK/rel.bhid" ] || fail refusal "the relative path request wrote rel.bhid"
say "PASS refusals: bad layer, relative file, hidden_from past the end, embeds, hidden_file without layer give error lines, the engine stays alive"

# ---------- check 6: header, size, tok[] ----------
check6() { # file layer id pos0 label run [prompt ids, default the 117-token prompt]
  local f=$1 L=$2 id=$3 p0=$4 n sz hid gen ngen want got pids=${7:-$PROMPT_IDS} np=$NPROMPT
  [ -z "${7:-}" ] || np=$NLONG
  [ "$(head -c 4 "$f")" = "BHID" ] || fail "check 6" "$5: magic is not BHID"
  [ "$(word_at "$f" 1)" = 1 ] || fail "check 6" "$5: version is not 1"
  n=$(word_at "$f" 2)
  [ "$(word_at "$f" 3)" = "$H" ] || fail "check 6" "$5: n_embd is not $H"
  [ "$(word_at "$f" 4)" = "$L" ] || fail "check 6" "$5: layer is not $L"
  [ "$(word_at "$f" 5)" = "$p0" ] || fail "check 6" "$5: pos0 is not $p0"
  [ "$(word_at "$f" 6)" = "$np" ] || fail "check 6" "$5: n_prompt is not $np"
  sz=$(stat -c %s "$f")
  [ "$sz" = "$((32 + 4 * n + 4 * n * H))" ] || fail "check 6" "$5: size $sz is not 32 + 4n + 4nH for n=$n"
  gen=$(tokens_of "$WORK/$6.out" "$id"); ngen=$(echo "$gen" | wc -w)
  [ "$n" = "$((np + ngen - 1 - p0))" ] || fail "check 6" "$5: n_rows $n, expected $((np + ngen - 1 - p0)) from $ngen generated ids"
  hid=$(grep "^{\"id\":$id,\"hid\":" "$WORK/$6.out" | sed -n 's/.*"rows":\([0-9]*\),"layer":\([0-9]*\),"file":"\(.*\)"}}$/\1 \2 \3/p')
  [ "$hid" = "$n $L $f" ] || fail "check 6" "$5: hid line '$hid' differs from '$n $L $f'; (size-32)/(4+4*$H) = $(( (sz - 32) / (4 + 4 * H) ))"
  want=$(echo "$pids $gen" | awk -v s="$p0" -v n="$n" '{ for (i = s + 1; i <= s + n; i++) printf "%s%s", $i, (i < s + n ? " " : "") }')
  got=$(od -An -t d4 -v -j 32 -N $((4 * n)) "$f" | tr -s ' \n' ' ' | sed 's/^ //; s/ $//')
  [ "$got" = "$want" ] || fail "check 6" "$5: tok[] differs from the prompt and generated ids"
  say "PASS check 6 ($5): header ok, size $sz = 32 + 4*$n + 4*$n*$H, hid rows $n = (size-32)/(4+4*$H), tok[] = prompt + generated ids, $n rows from pos0 $p0"
}
check6 "$A30" 30 2 0 "layer 30, batched prefill" p1
check6 "$B30" 30 3 0 "layer 30, repeat" p1
check6 "$A15" 15 4 0 "layer 15, batched prefill" p1
check6 "$P30" 30 10 100 "layer 30, hidden_from 100" p1
check6 "$C30" 30 11 0 "layer 30, after refusals" p1
check6 "$WORK/z30.bhid" 30 1 0 "layer 30, BARO_PREFILL=0" p2
check6 "$WORK/z15.bhid" 15 2 0 "layer 15, BARO_PREFILL=0" p2
check6 "$WORK/l30.bhid" 30 1 0 "layer 30, long prompt, batched prefill" p5 "$LONG_IDS"
check6 "$WORK/zl30.bhid" 30 1 0 "layer 30, long prompt, BARO_PREFILL=0" p6 "$LONG_IDS"
n_a=$(word_at "$A30" 2); n_p=$(word_at "$P30" 2)
cmp -s -i $((32 + 4 * n_a + 100 * H * 4)):$((32 + 4 * n_p)) -n $((n_p * H * 4)) "$A30" "$P30" || fail "check 6" "hidden_from 100 rows differ from rows 100 on of the full file"
say "PASS check 6: the hidden_from 100 file holds rows 100 to $((n_a - 1)) of the full file, byte for byte"

grep -h '"hid"' "$WORK/p1.out" "$WORK/p2.out" > "$WORK/hid-lines.txt"
grep -h '"error"' "$WORK/p1.out" "$WORK/p3.out" > "$WORK/error-lines.txt"
grep -h '"done":true' "$WORK/p1.out" "$WORK/p2.out" "$WORK/p3.out" "$WORK/p4.out" | sed 's/"load_[a-z_]*":[0-9.e-]*,//g' > "$WORK/done-lines.txt"
for f in "$A30" "$A15" "$WORK/z30.bhid" "$P30"; do echo "$(basename "$f") $(od -An -t u4 -v -j 0 -N 32 "$f" | tr -s ' ' ' ') size $(stat -c %s "$f") sha256 $(sha_of "$f")"; done > "$WORK/headers.txt"
say "ALL PASS: checks 1 to 6 on $(basename "$PACK") at BARO_TMAX 16384; receipts in exchange/receipts/xfuse/t3/"
cp "$WORK/summary.txt" "$WORK/readback.txt" "$WORK/shas.txt" "$WORK/hid-lines.txt" "$WORK/error-lines.txt" "$WORK/done-lines.txt" "$WORK/headers.txt" "$RCPT/"
