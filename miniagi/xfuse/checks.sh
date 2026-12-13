#!/usr/bin/env bash
# xfuse trainer checks. Receipts (appended per stage): exchange/receipts/xfuse/t5/<stage>.txt. Spec: docs/design/xfuse.md 6.8, 6.9.
#   checks.sh build         CPU: build xalign test + xbridge + xdata + xfuse + xdump, run the xalign test
#   checks.sh tiny          GPU: tiny synthetic set (tools/xfuse_oracle.py gen), xfuse check dumps params + grads of batch 0 (f32 GEMMs)
#   checks.sh tiny-oracle   CPU: torch float64 recompute, every tensor rel L2 <= 1e-4; the gate must fail at 1e-9
#   checks.sh gate0         GPU: g = 0 gives the linear path byte for byte (tiny, and the smoke set when it exists)
#   checks.sh rerun         GPU: two same-seed tiny runs give byte-identical step-N.xbr; another seed and shuffle=1 differ
#   checks.sh resume        GPU: a run resumed from step 20 gives the same step-60.xbr as the uninterrupted run
#   checks.sh data          CPU: smoke dataset (80 GSM8K train items, Llama-3.1-8B layer 30 rows through llama.cpp, 64 train 16 val)
#   checks.sh smoke         GPU: matched 300 steps, shuffle=1, same-seed rerun, resume at 100, gate0, predictions, xbridge apply
# GPU stages run INSIDE one gpu-wait job:  gpu-wait run --shared --vram 8 --mem 16 --timeout 1200 -- bash miniagi/xfuse/checks.sh smoke
# Every line printed is also appended to the stage receipt; exit non-zero on the first failed check (smoke: 3 when a learning prediction is missed).
set -euo pipefail
cd "$(dirname "$0")/../.."
MOJO=${MOJO:-./.venv/bin/mojo}
PY="${ORACLE_PY:-.work/oracle-venv/bin/python} -P"
W=.work/xfuse/t5
B=$W/bin
R=exchange/receipts/xfuse/t5
LLAMA_GGUF=${LLAMA_GGUF:-$HOME/Models/llama-3.1-8b-instruct-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}
ORN_GGUF=${ORN_GGUF:-$HOME/Models/ornith-1.5-9b-q4_K_M/Ornith-1.5-9B-Q4_K_M.gguf}
PACK=${PACK:-$HOME/.cache/baro/ornith-1.5-9b/packs/kq}
LLAMA_CPP=${LLAMA_CPP:-$HOME/Projects/imports/llama.cpp}
ROOT=${XFUSE_CACHE:-$HOME/.cache/baro/xfuse/llama31-8b-to-ornith15-9b/smoke}
DATA=$ROOT/data
TINY=$W/tiny
mkdir -p "$R" "$W" "$B"
stage=${1:-}
rc_file=$R/$stage.txt
log() { echo "$*" | tee -a "$rc_file"; }
run() { log "\$ $*"; "$@" 2>&1 | tee -a "$rc_file"; return "${PIPESTATUS[0]}"; }
fail() { log "FAIL $1: $2"; exit 1; }
hdr() { : > "$rc_file"; log "# $stage · $(date -Is) · HEAD $(git rev-parse --short HEAD) · xfuse bin sha $(sha256sum $B/xfuse 2>/dev/null | cut -c1-12)"; }
in_job() { [ -n "${GPU_WAITING_ROOM_JOB:-}" ] || fail gpu "stage $stage needs gpu-wait run --shared --vram N --mem M --timeout S -- bash $0 $stage"; }
has() { local t; t=$(cat "$2" 2>/dev/null || true); [[ "$t" == *"$1"* ]]; }
vram_mb() { for c in /sys/class/drm/card*/device/mem_info_vram_total; do d=$(dirname "$c"); if [ "$(cat "$c")" -gt 8000000000 ]; then echo $(( $(cat "$d/mem_info_vram_used") >> 20 )) $(( ($(cat "$c") - $(cat "$d/mem_info_vram_used")) >> 20 )); return; fi; done; echo "-1 -1"; }
kvget() { awk -v s="$2" -v k="$3" '$1 == "step" && $2 == s { for (i = 3; i < NF; i++) if ($i == k) { print $(i + 1); exit } }' "$1"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
ge() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }

case "$stage" in
build)
  hdr
  run $MOJO build miniagi/xfuse/test_xalign.mojo -I miniagi/xfuse -o $B/test_xalign
  run $B/test_xalign
  run $MOJO build miniagi/xfuse/xbridge.mojo -I miniagi/xfuse -I serve -o $B/xbridge
  run $MOJO build miniagi/xfuse/xdata.mojo -I miniagi/xfuse -I serve -I . -o $B/xdata
  run $MOJO build miniagi/xfuse/xfuse.mojo -I miniagi/xfuse -I miniagi/bridge -I miniagi/latent -I miniagi/train -I serve -o $B/xfuse
  run g++ -O2 -std=c++17 miniagi/xfuse/xdump.cpp -I $LLAMA_CPP/include -I $LLAMA_CPP/ggml/include -L $LLAMA_CPP/build/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,$LLAMA_CPP/build/bin -o $B/xdump
  log "built $B: xbridge $(sha256sum $B/xbridge | cut -c1-12) xfuse $(sha256sum $B/xfuse | cut -c1-12) xdata $(sha256sum $B/xdata | cut -c1-12)"
  ;;
tiny)
  hdr
  in_job
  rm -rf $TINY $W/case-tiny; mkdir -p $W/case-tiny
  run $PY tools/xfuse_oracle.py gen $TINY 1
  log "vram_used_MB free_MB at start $(vram_mb)"
  run $B/xfuse check data=$TINY case=$W/case-tiny b=16 r=48 seed=1 ginit=0.3
  [ -s $W/case-tiny/grad.f32 ] || fail tiny "no grad.f32 written"
  ;;
tiny-oracle)
  hdr
  [ -s $W/case-tiny/grad.f32 ] || fail tiny-oracle "run the tiny stage first ($W/case-tiny is empty)"
  run $PY tools/xfuse_oracle.py check $W/case-tiny $TINY 1e-4 || fail tiny-oracle "a tensor is above rel L2 1e-4"
  if $PY tools/xfuse_oracle.py check $W/case-tiny $TINY 1e-9 > $W/tiny-oracle-mutant.txt 2>&1; then
    fail tiny-oracle "the gate passed at tolerance 1e-9: it cannot fail"
  fi
  log "gate can fail: the same case at tolerance 1e-9 exits non-zero ($(grep -c FAIL $W/tiny-oracle-mutant.txt) tensors flagged)"
  log "tiny-oracle PASS"
  ;;
gate0)
  hdr
  in_job
  [ -s $TINY/meta.txt ] || run $PY tools/xfuse_oracle.py gen $TINY 1
  run $B/xfuse gate0 data=$TINY b=16 r=48 f32=1
  if [ -s $DATA/meta.txt ]; then
    log "vram_used_MB free_MB at start $(vram_mb)"
    run $B/xfuse gate0 data=$DATA b=512 r=1024
  else
    log "smoke data not built yet: real-size gate0 skipped (the smoke stage runs it)"
  fi
  has 'GATE0 PASS' $rc_file || fail gate0 "no GATE0 PASS line"
  ;;
rerun)
  hdr
  in_job
  [ -s $TINY/meta.txt ] || run $PY tools/xfuse_oracle.py gen $TINY 1
  A="data=$TINY b=16 r=48 f32=1 steps=40 every=20 ckpt=20 warmup=4 lr=3e-3"
  for n in a b; do rm -rf $W/rr-$n; run $B/xfuse train $A seed=3 out=$W/rr-$n; done
  rm -rf $W/rr-seed; run $B/xfuse train $A seed=4 out=$W/rr-seed
  rm -rf $W/rr-shuf; run $B/xfuse train $A seed=3 shuffle=1 out=$W/rr-shuf
  a=$(sha $W/rr-a/step-40.xbr); b=$(sha $W/rr-b/step-40.xbr)
  log "same seed: step-40 sha256 $a $b"
  [ "$a" = "$b" ] || fail rerun "same-seed checkpoints differ"
  [ "$a" != "$(sha $W/rr-seed/step-40.xbr)" ] || fail rerun "another seed gave the same checkpoint (seed inert)"
  [ "$a" != "$(sha $W/rr-shuf/step-40.xbr)" ] || fail rerun "shuffle=1 gave the same checkpoint (flag inert)"
  log "rerun PASS: same seed identical, another seed and shuffle=1 differ"
  ;;
resume)
  hdr
  in_job
  [ -s $TINY/meta.txt ] || run $PY tools/xfuse_oracle.py gen $TINY 1
  A="data=$TINY b=16 r=48 f32=1 steps=60 every=20 ckpt=20 warmup=4 lr=3e-3 seed=3"
  rm -rf $W/rs-full $W/rs-res
  run $B/xfuse train $A out=$W/rs-full
  run $B/xfuse train $A out=$W/rs-res resume=$W/rs-full/step-20.opt
  a=$(sha $W/rs-full/step-60.xbr); b=$(sha $W/rs-res/step-60.xbr)
  log "resume at step 20: step-60 sha256 uninterrupted $a resumed $b"
  [ "$a" = "$b" ] || fail resume "resumed run differs from the uninterrupted run"
  [ "$(sha $W/rs-full/step-40.opt)" = "$(sha $W/rs-res/step-40.opt)" ] || fail resume "step-40 moments differ"
  log "resume PASS"
  ;;
data)
  hdr
  [ -x $B/xdump ] && [ -x $B/xdata ] && [ -x $B/xbridge ] || fail data "run the build stage first"
  rm -rf $ROOT $W/dump; mkdir -p $DATA $W/dump
  run $B/xdata texts $HOME/Models/datasets/gsm8k/main/train.jsonl $W/dump 80
  run $B/xdata spans $W/dump/prompts.txt $LLAMA_GGUF $ORN_GGUF $W/dump
  log "llama.cpp CPU rows: 80 prompts, layer 30 (HIP_VISIBLE_DEVICES=-1; GPU_CPU_ALLOW: the spec fixes src=llamacpp rows on the CPU, the card is shared)"
  log "$ xdump $LLAMA_GGUF 30 prompts.txt $W/dump 8 (loader noise in $W/dump/xdump.log)"
  GPU_CPU_ALLOW=1 HIP_VISIBLE_DEVICES=-1 $B/xdump $LLAMA_GGUF 30 $W/dump/prompts.txt $W/dump 8 > $W/dump/xdump.log 2>&1 || fail data "xdump failed, see $W/dump/xdump.log"
  log "xdump: $(grep -c '^p[0-9]* tokens' $W/dump/xdump.log) prompts dumped, last: $(grep '^p[0-9]* tokens' $W/dump/xdump.log | tail -1)"
  n=$(wc -l < $W/dump/prompts.txt)
  : > $W/dump/pairs.log
  for k in $(seq 0 $((n - 1))); do
    cmp -s <(tr -d '\n' < $W/dump/p$k.ids) <(tr -d '\n' < $W/dump/p$k.mids) || fail data "prompt $k: llama.cpp ids differ from our tokenizer ids"
    id=$(sed -n "$((k + 1))p" $W/dump/items.txt)
    split=train; [ "$k" -ge 64 ] && split=val
    $B/xbridge pairs $W/dump/p$k.bhid $W/dump/p$k.spans $W/dump/p$k.sids $DATA $id $split >> $W/dump/pairs.log
  done
  nrows=$(( $(stat -c %s $DATA/tgt.i32) / 4 ))
  log "ids of llama.cpp and our tokenizer equal on all $n prompts; pairs appended: $(wc -l < $W/dump/pairs.log) items, $nrows rows"
  msha=$(sha $LLAMA_GGUF); ssha=$(sed -n 's/.*"pack_sha256": "\([0-9a-f]*\)".*/\1/p' $PACK/identity.json)
  echo "hm=4096 hs=4096 vocab=248320 layer=30 member=llama31-8b speaker=ornith15-9b src=llamacpp n=$nrows speaker_pack=$PACK speaker_pack_sha=$ssha member_pack_sha=$msha" > $DATA/meta.txt
  run $B/xdata freq $DATA
  log "one real TRAIN pair (item 0, speaker token | aligned member row | member token):"
  run $B/xdata show $W/dump/p0.spans $W/dump/p0.mids $W/dump/p0.sids $LLAMA_GGUF $ORN_GGUF 14
  log "one real VAL pair (item 64):"
  run $B/xdata show $W/dump/p64.spans $W/dump/p64.mids $W/dump/p64.sids $LLAMA_GGUF $ORN_GGUF 14
  log "data PASS: $DATA"
  ;;
smoke)
  hdr
  in_job
  [ -s $DATA/meta.txt ] || fail smoke "run the data stage first"
  S=$W/smoke; rm -rf $S; mkdir -p $S
  log "gpu-wait list before:"; gpu-wait list 2>&1 | head -12 | tee -a "$rc_file" || true
  read -r used free < <(vram_mb)
  rows=$(( $(stat -c %s $DATA/tgt.i32) / 4 ))
  log "STATE: model np 29364225 (hm 4096 hs 4096 r 1024), data rows $rows (64 train + 16 val items), batch 512, 300 steps, 4 runs; VRAM used ${used} MB free ${free} MB; table 2 GB bf16 -> 4 GB f32 unit rows + 0.5 GB logits"
  log "gate0 (real size, bf16 GEMMs):"
  run $B/xfuse gate0 data=$DATA b=512 r=1024
  has 'GATE0 PASS' $rc_file || fail smoke "gate0 did not pass"
  fq=$($B/xdata freq $DATA)
  log "$fq"
  share=$(sed -n 's/^freq val.*share //p' <<<"$fq")
  nulog=$($B/xfuse nu data=$DATA)
  log "$nulog"
  if [[ "$(cat $DATA/meta.txt)" != *" nu="* ]]; then nu=$(awk '{print $2}' <<<"$nulog"); sed -i "s/\$/ nu=$nu/" $DATA/meta.txt; fi
  A="data=$DATA steps=300 b=512 r=1024 every=25 ckpt=100 seed=1"
  run $B/xfuse train $A out=$S/matched
  cp $rc_file $S/receipt.partial
  run $B/xfuse train $A shuffle=1 out=$S/shuffled
  run $B/xfuse train $A out=$S/rerun
  run $B/xfuse train $A out=$S/resumed resume=$S/matched/step-100.opt
  log "gpu-wait list after:"; gpu-wait list 2>&1 | head -12 | tee -a "$rc_file" || true
  awk '/^\$ .*xfuse train/ { n++ } n > 0 { print > ("'$S'/run" n ".log") }' "$rc_file"
  ml=$S/run1.log; sl=$S/run2.log
  v0=$(kvget $ml 0 val_ce); v300=$(kvget $ml 300 val_ce); top1=$(kvget $ml 300 val_top1); sv300=$(kvget $sl 300 val_ce)
  tr0=$(kvget $ml 0 train_ce); tr300=$(kvget $ml 300 train_ce); sep_m=$(kvget $ml 300 sep); sep_s=$(kvget $sl 300 sep)
  ma=$(sha $S/matched/step-300.xbr); ra=$(sha $S/rerun/step-300.xbr); rs=$(sha $S/resumed/step-300.xbr)
  log "step-300.xbr sha256: matched $ma"
  log "                     rerun   $ra"
  log "                     resumed $rs"
  log "numbers: val_ce step0 $v0 step300 $v300 top1 $top1 (most frequent val target share $share) | shuffled val_ce step300 $sv300 | train_ce $tr0 -> $tr300 | sep matched $sep_m shuffled $sep_s"
  miss=0
  if awk -v a="$v0" 'BEGIN { exit !(a >= 11.5 && a <= 14.0) }'; then log "(e) MET step-0 val CE $v0 in [11.5, 14.0]"; else log "(e) MISSED step-0 val CE $v0 outside [11.5, 14.0]: loss, table or tau is wrong, read nothing else"; miss=1; fi
  if [ "$ma" = "$ra" ]; then log "(c-i) MET same-seed rerun step-300.xbr identical"; else fail smoke "(c-i) MISSED rerun differs"; fi
  if [ "$ma" = "$rs" ]; then log "(c-ii) MET resume at step 100 gives the identical step-300.xbr"; else fail smoke "(c-ii) MISSED resume differs"; fi
  log "(c-iii) MET gate0 byte equality (GATE0 PASS above)"
  if has 'tiny-oracle PASS' $R/tiny-oracle.txt; then log "(d) MET oracle bar rel L2 <= 1e-4 (receipt tiny-oracle.txt)"; else log "(d) MISSED no tiny-oracle PASS receipt"; miss=1; fi
  d=$(awk -v a="$v0" -v b="$v300" 'BEGIN { print a - b }')
  if ge "$d" 1.0 && awk -v t="$top1" -v s="$share" 'BEGIN { exit !(t > s) }'; then log "(a) MET val CE fell $d nat (>= 1.0) and val top-1 $top1 > share $share"; else log "(a) MISSED val CE fell $d nat, top-1 $top1, most frequent share $share"; miss=1; fi
  d=$(awk -v a="$sv300" -v b="$v300" 'BEGIN { print a - b }')
  if ge "$d" 1.0; then log "(b) MET shuffled val CE $sv300 is $d nat above matched $v300"; else log "(b) MISSED shuffled val CE $sv300 is $d nat above matched $v300 (need 1.0)"; miss=1; fi
  d=$(awk -v a="$tr0" -v b="$tr300" 'BEGIN { print a - b }')
  if ge "$d" 3.0; then log "(f) MET train CE fell $d nat ($tr0 -> $tr300)"; else log "(f) MISSED train CE fell $d nat ($tr0 -> $tr300), need 3.0"; miss=1; fi
  if awk -v m="$sep_m" -v s="$sep_s" 'BEGIN { exit !(m > 0.5 && s < 0.5 && s > -0.5) }'; then log "(g) MET sep matched $sep_m (> 0.5), shuffled $sep_s (within 0.5 of 0)"; else log "(g) MISSED sep matched $sep_m shuffled $sep_s"; miss=1; fi
  res=$(awk '/^RESULT/' $ml)
  dv=$(sed -n 's/.*vram_own_peak_MB \([0-9-]*\).*/\1/p' <<<"$res")
  if [ "${dv:--1}" -ge 0 ] && [ "$dv" -lt 8192 ]; then log "(h) MET peak VRAM of the matched training process ${dv} MB < 8192"; else log "(h) MISSED peak VRAM of the matched training process ${dv:-unknown} MB"; miss=1; fi
  log "the smoke proves the trainer, not the bridge: 300 steps on 64 items is far under the budget of a real run"
  log "xbridge as a user (CPU, item 0 of the dataset):"
  run $B/xbridge apply $S/matched/step-300.xbr $W/dump/p0.bhid $W/dump/p0.spans $S/ONE.bemb
  info=$($B/xbridge info $S/ONE.bemb); log "$info"
  n_tok=$(awk '{for (i = 1; i <= NF; i++) if ($i == "n_tok") print $(i + 1)}' <<<"$info")
  want=$(( 20 + 12 * n_tok + 4 * n_tok * 4096 ))
  [ "$(stat -c %s $S/ONE.bemb)" = "$want" ] || fail smoke "ONE.bemb is $(stat -c %s $S/ONE.bemb) bytes, want $want"
  [[ "$info" == *"n_embd 4096 n_pos $n_tok "* ]] || fail smoke "bemb header: n_embd 4096 and n_pos = n_tok expected"
  log "ONE.bemb: n_embd 4096, n_pos = n_tok = $n_tok, size $want = 20 + 12n + 4n*4096 OK"
  cp $S/matched/step-300.xbr $W/smoke-step-300.xbr
  rm -f $S/*/step-200.* $S/shuffled/*.opt $S/rerun/*.opt $S/resumed/*.opt $S/matched/step-300.opt $S/matched/step-200.opt
  if [ "$miss" = 0 ]; then log "smoke PASS (every prediction met)"; else log "smoke finished with MISSED predictions above (reported as measured, not re-cut)"; exit 3; fi
  ;;
*)
  echo "usage: checks.sh build|tiny|tiny-oracle|gate0|rerun|resume|data|smoke"; exit 2
  ;;
esac
