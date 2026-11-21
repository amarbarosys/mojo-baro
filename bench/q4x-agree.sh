#!/usr/bin/env bash
# qwen4exp teacher-forced agreement against llama.cpp on the same GGUF, split into jobs of at most 300 s
# (bench/q4x-gate.sh is the one-job form, 5400 s). Bar unchanged (frozen 2026-10-09): mean(ours) >= mean(ctrl) - 2 pp.
#   REF  llama-server -ngl 99 --cpu-moe, greedy NT ids per prompt
#   CTRL llama-server -ngl 0, teacher-forced on the REF ids (same-arm control: what llama.cpp itself reaches)
#   OURS the engine forced with the REF ids: paged (Q4X_PACK) on every prompt, unpaged on the first prompt;
#        the paged and the unpaged ids of that prompt must be equal (paging does not change routing)
# usage: bench/q4x-agree.sh OUT ref|ctrl|ours|score [NP=4] [NT=32]     ref, ctrl and ours queue themselves under gpu-wait
#   Every step resumes: a prompt whose output file is complete is skipped, so a job cut at 300 s is queued again.
#   env ENGINE (default .work/moe-paging/q4x-page)  PACK (experts.bin)  SRV (llama-server)  PRIO  GPU_DRY=1 (stop before the queue)
set -euo pipefail
OUT=${1:?usage: q4x-agree.sh OUT ref|ctrl|ours|score [NP] [NT]}; STEP=${2:?step}; NP=${3:-4}; NT=${4:-32}
REPO=$(cd "$(dirname "$0")/.." && pwd); . "$REPO/bench/min16k.sh"; min16k 16640 16000
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-BARO-d37ec15-00001-of-00003.gguf}
SRV=${SRV:-$HOME/Projects/imports/llama.cpp/build/bin/llama-server}
ENGINE=$(realpath "${ENGINE:-$REPO/.work/moe-paging/q4x-page}"); PACK=${PACK:-$HOME/Models/qwen3.8-flash-next/paged/experts.bin}
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$REPO"; mkdir -p "$OUT"; OUT=$(realpath "$OUT")
PROMPTS=$(ls bench/mtp-prompts/*.txt | head -n "$NP")
if [ "$STEP" = score ]; then
  for p in $PROMPTS; do b=$(basename "$p" .txt)
    [ "$(wc -l < "$OUT/$b.ours")" = "$NT" ] && [ "$(wc -l < "$OUT/$b.ctrl")" = "$NT" ] && [ "$(jq length "$OUT/$b.ref")" = "$NT" ] || fail score "$b: ref/ctrl/ours are not all $NT ids"
  done
  b1=$(basename "$(echo "$PROMPTS" | head -1)" .txt)
  cmp -s "$OUT/$b1.ours" "$OUT/$b1.base" || fail identity "$b1: paged ids differ from unpaged ids (see $OUT/$b1.ours and .base)"
  echo "identity PASS: $b1 paged ids equal unpaged ids ($NT positions)"
  cat "$OUT"/arm-*.txt 2>/dev/null | grep -E '^(ref|ctrl|ours) arm' || true
  python3 tools/q4x-gate-score.py "$OUT" $PROMPTS; exit $?
fi
if [ -z "${Q4X_AGREE_INNER:-}" ]; then
  for f in "$GGUF" "$SRV"; do [ -e "$f" ] || fail setup "missing $f"; done
  case "$STEP" in
    ref)  V=8;  M=24;;
    ctrl) V=2;  M=24;;
    ours) V=11; M=14; for f in "$ENGINE" "$PACK"; do [ -e "$f" ] || fail setup "missing $f"; done;;
    *) fail usage "step $STEP";;
  esac
  echo "cost: step $STEP, $NP prompts x $NT ids, one job <= 300 s, vram $V GB shared, mem cap $M GB"
  [ -z "${GPU_DRY:-}" ] || { echo "dry PASS: not queued"; exit 0; }
  exec gpu-wait run --label "q4x-agree-$STEP" ${PRIO:+--priority "$PRIO"} --shared --vram "$V" --mem "$M" --timeout 300 -- env Q4X_AGREE_INNER=1 HOME="$HOME" PATH="$PATH" \
    ENGINE="$ENGINE" PACK="$PACK" SRV="$SRV" Q4X_GGUF="$GGUF" bash "$REPO/bench/q4x-agree.sh" "$OUT" "$STEP" "$NP" "$NT"
fi
SPID=""
trap '[ -z "$SPID" ] || kill "$SPID" 2>/dev/null || true' EXIT
serve() {  # $1 = flags, $2 = log
  "$SRV" -m "$GGUF" $1 -c 16640 -np 1 --port 8093 > "$2" 2>&1 &
  SPID=$!
  for _ in $(seq 240); do curl -sf localhost:8093/health > /dev/null 2>&1 && return 0; kill -0 "$SPID" 2>/dev/null || fail serve "llama-server exited, log $2"; sleep 1; done
  fail serve "llama-server not ready in 240 s, log $2"
}
arm() { echo "$STEP arm: $(date -Is) commit $(git rev-parse --short HEAD) $*" | tee "$OUT/arm-$STEP.txt"; }
case "$STEP" in
ref)
  arm "srv=$SRV sha256 $(sha256sum "$(dirname "$SRV")/libllama.so" | cut -c1-16) flags='-ngl 99 --cpu-moe -c 16640'"
  serve "-ngl 99 --cpu-moe" "$OUT/ref-server.log"
  for p in $PROMPTS; do b=$(basename "$p" .txt)
    [ -s "$OUT/$b.ref" ] && [ "$(jq length "$OUT/$b.ref")" = "$NT" ] && { echo "ref $b kept"; continue; }
    jq -Rs '{content: .}' < "$p" | curl -sf localhost:8093/tokenize -d @- | jq -c .tokens > "$OUT/$b.prompt"
    t0=$(date +%s.%N)
    jq -n --argjson pr "$(cat "$OUT/$b.prompt")" --argjson n "$NT" '{prompt: $pr, n_predict: $n, temperature: 0, top_k: 1, return_tokens: true, cache_prompt: false}' \
      | curl -sf localhost:8093/completion -d @- > "$OUT/$b.ref.json"
    jq -c .tokens "$OUT/$b.ref.json" > "$OUT/$b.ref.tmp"; jq -r .content "$OUT/$b.ref.json" > "$OUT/$b.ref.text"
    [ "$(jq length "$OUT/$b.ref.tmp")" = "$NT" ] || fail ref "$b: $(jq length "$OUT/$b.ref.tmp") ids"
    mv "$OUT/$b.ref.tmp" "$OUT/$b.ref"
    echo "ref $b $NT ids in $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s: $(head -c 80 "$OUT/$b.ref.text" | tr '\n' ' ')"
  done;;
ctrl)
  arm "srv=$SRV flags='-ngl 0 -c 16640'"
  serve "-ngl 0" "$OUT/ctrl-server.log"
  for p in $PROMPTS; do b=$(basename "$p" .txt)
    [ -s "$OUT/$b.ref" ] || fail ctrl "$b has no REF ids yet"
    have=0; [ -f "$OUT/$b.ctrl" ] && have=$(wc -l < "$OUT/$b.ctrl")
    for i in $(seq "$have" $((NT - 1))); do
      jq -n --argjson pr "$(cat "$OUT/$b.prompt")" --argjson r "$(cat "$OUT/$b.ref")" --argjson i "$i" '{prompt: ($pr + $r[:$i]), n_predict: 1, temperature: 0, top_k: 1, return_tokens: true, cache_prompt: true}' \
        | curl -sf localhost:8093/completion -d @- | jq -r '.tokens[0]' >> "$OUT/$b.ctrl"
    done
    echo "ctrl $b $(wc -l < "$OUT/$b.ctrl") ids"
  done;;
ours)
  arm "engine=$ENGINE sha256 $(sha256sum "$ENGINE" | cut -c1-16) pack=$PACK knobs='Q4X_TMAX=16640 Q4X_ECACHE_GB=4 Q4X_RAM_GB=2 Q4X_WARM=0; base: Q4X_ZC=0'"
  run1() {  # $1 prompt base, $2 out ids, $3 log, rest: env
    local b=$1 o=$2 l=$3; shift 3
    [ -s "$o" ] && [ "$(wc -l < "$o")" = "$NT" ] && { echo "ours $(basename "$o") kept"; return 0; }
    env "$@" Q4X_FORCE="$(jq -r 'join(",")' "$OUT/$b.ref")" Q4X_TMAX=16640 Q4X_ECACHE_GB=4 Q4X_WARM=0 MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2 \
      "$ENGINE" "$GGUF" "$NT" $(jq -r 'join(" ")' "$OUT/$b.prompt") > "$l" 2>&1 || fail ours "$b: engine failed, log $l"
    grep '^ids' "$l" | cut -d' ' -f2- | tr ' ' '\n' > "$o.tmp"
    [ "$(wc -l < "$o.tmp")" = "$NT" ] || fail ours "$b: $(wc -l < "$o.tmp") ids, log $l"
    mv "$o.tmp" "$o"; echo "ours $(basename "$o") done: $(grep -m1 '^gen ms/token' "$l") | $(grep -m1 '^paging' "$l" | cut -c1-150)"
  }
  for p in $PROMPTS; do b=$(basename "$p" .txt); [ -s "$OUT/$b.ref" ] || fail ours "$b has no REF ids yet"
    run1 "$b" "$OUT/$b.ours" "$OUT/$b.ours.log" Q4X_PACK="$PACK" Q4X_RAM_GB=2
  done
  b1=$(basename "$(echo "$PROMPTS" | head -1)" .txt)
  run1 "$b1" "$OUT/$b1.base" "$OUT/$b1.base.log" Q4X_ZC=0;;
esac
echo "step $STEP PASS"
