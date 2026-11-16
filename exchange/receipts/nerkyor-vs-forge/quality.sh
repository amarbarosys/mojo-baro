#!/usr/bin/env bash
# S4 quality row for one model without a BARO bake: the repo's task eval (bench/quality-task-ids.py, 120 e8 tasks, thinking off, 300 tokens,
# identical ids to both arms) plus llama.cpp perplexity on wikitext-2 (c512, 8 chunks, the bench/quality-run.sh setting).
# usage: .work/nerkyor/quality.sh TAG GGUF ENGINE PACK "ENGINE_ENV" SPEC OUTDIR VRAM_GB
#   TAG        label for the summary lines
#   ENGINE_ENV extra env for our arm, applied through --env (BARO_TMAX=16384 is always added)
#   SPEC       1: our arm decodes with MTP spec (T=0 ids equal by the accept rule), 0: plain
# CPU steps (llama tokenizer server, prep, score) run outside gpu-wait; each GPU step is its own gpu-wait job with --timeout.
# Stands in for `tools/baro eval KEY`, which needs a BARO bake with baro.run.* keys (A has none yet, B cannot be baked: no gemma4 arch in bake.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
usage="usage: .work/nerkyor/quality.sh TAG GGUF ENGINE PACK ENGINE_ENV SPEC OUTDIR VRAM_GB"
tag=${1:?$usage}; gguf=${2:?$usage}; eng=$(realpath "${3:?$usage}"); pack=$(realpath "${4:?$usage}"); renv=${5-}; spec=${6:?$usage}
out=$(realpath -m "${7:?$usage}"); vram=${8:?$usage}
qmax=${QMAX:-300}; skip_ppl=${SKIP_PPL:-0}   # QMAX: generation cap for both arms (16000 for the brief); SKIP_PPL=1 leaves the perplexity step out
[ "${QMAX_ALLOW_LOW:-0}" = 1 ] || { . bench/min16k.sh; min16k 16384 "$qmax"; }   # the brief's floor: a cap under 16000 voids most tasks of a reasoning model (A at 300: 93 of 120)
np=8; [ "$qmax" -gt 300 ] && np=${NP:-2}   # llama.cpp slots: each slot holds 16384 ids, so a 16000-token cap needs np x 16384 context
PY=$PWD/.venv/bin/python3; LB=$HOME/llama.cpp/build/bin; WIKI=$HOME/Models/quant-lab/wikitext-2-raw/wiki.test.raw
die() { echo "FAIL $1: $2" | tee -a "$out/SUMMARY.txt"; exit 1; }
ok() { echo "OK $tag $1: $2" | tee -a "$out/SUMMARY.txt"; }
mkdir -p "$out/task"; : > "$out/SUMMARY.txt"
for f in "$gguf" "$eng" "$pack/index.txt" "$WIKI" "$LB/llama-server" "$LB/llama-perplexity" "$PY"; do [ -e "$f" ] || die setup "missing $f"; done
free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
TOKP=$(free_port); LP=$(free_port)
echo "tag=$tag gguf=$gguf engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack env='BARO_TMAX=16384 $renv' spec=$spec llama.cpp=$(git -C "$HOME/llama.cpp" rev-parse --short HEAD) tree=$(git rev-parse --short HEAD)" | tee "$out/arm.txt"
"$LB/llama-server" -m "$gguf" -ngl 0 -c 8192 -t 8 --host 127.0.0.1 --port "$TOKP" > "$out/tok-server.log" 2>&1 &
TOKPID=$!
trap 'kill $TOKPID 2>/dev/null || true' EXIT
for _ in $(seq 600); do curl -sf "localhost:$TOKP/health" >/dev/null 2>&1 && break; kill -0 $TOKPID 2>/dev/null || die tok "cpu tokenizer server exited, see $out/tok-server.log"; sleep 1; done
TOK=http://127.0.0.1:$TOKP
"$PY" bench/quality-task-ids.py prep --tok-url "$TOK" --out "$out/task" > "$out/task.log" 2>&1 || die prep "$out/task.log"
ok prep "$(tail -1 "$out/task.log")"
gpu-wait run --vram "$vram" --priority 20 --timeout "${OURS_TIMEOUT:-3600}" --label "q-$tag-ours" -- bash -c 'card=$(for d in /sys/class/drm/card*/device; do [ -f $d/mem_info_vram_total ] && echo "$(cat $d/mem_info_vram_total) $d"; done | sort -n | tail -1 | cut -d" " -f2); echo $(( $(cat $card/mem_info_vram_used) >> 20 )) > "$1/ours.vbase"; ( while :; do echo $(( $(cat $card/mem_info_vram_used) >> 20 )); sleep 0.25; done ) > "$1/ours.vram" 2>/dev/null & s=$!; shift; "$@"; rc=$?; kill $s 2>/dev/null; exit $rc' _ "$out" env QUALITY_MAX_TOKENS="$qmax" "$PY" bench/quality-task-ids.py ours --engine "$eng" --pack "$pack" \
  --env "BARO_TMAX=16384 $renv" --spec "$spec" --out "$out/task" >> "$out/task.log" 2>&1 || die ours "$out/task.log"
ok ours "$(tail -1 "$out/task.log")"
vbase=$(cat "$out/ours.vbase")
ok vram "base $vbase MiB (read before the job), peak $(sort -n "$out/ours.vram" | tail -1) MiB, delta $(( $(sort -n "$out/ours.vram" | tail -1) - vbase )) MiB (ours arm, TMAX 16384)"
gpu-wait run --vram "$vram" --priority 20 --timeout 3600 --label "q-$tag-llama" -- bash -c '
  "$1" -m "$2" -c $((16384 * $6)) -np $6 -ngl 99 -fa on -ctk f16 -ctv f16 -t 8 --host 127.0.0.1 --port "$3" > "$4/llama-server.log" 2>&1 & p=$!
  trap "kill $p 2>/dev/null || true; wait $p 2>/dev/null || true" EXIT
  for _ in $(seq 600); do curl -sf localhost:$3/health >/dev/null 2>&1 && break; kill -0 $p || exit 1; sleep 1; done
  QUALITY_MAX_TOKENS=$7 "$5" bench/quality-task-ids.py llama --url http://127.0.0.1:$3 --out "$4/task"' _ "$LB/llama-server" "$gguf" "$LP" "$out" "$PY" "$np" "$qmax" >> "$out/task.log" 2>&1 || die llama "$out/task.log"
ok llama "$(tail -1 "$out/task.log")"
"$PY" bench/quality-task-ids.py score --tok-url "$TOK" --out "$out/task" >> "$out/task.log" 2>&1 || die score "$out/task.log"
ok task "$(tail -1 "$out/task.log")"
ok finish "cap $qmax; ours $(jq -c '[.items[].done.finish]|group_by(.)|map({(.[0]|tostring):length})|add' "$out/task/ours-ids.json") llama $(jq -c '[.items[].stop_type]|group_by(.)|map({(.[0]|tostring):length})|add' "$out/task/llama-ids.json") (length/limit = truncated, void not wrong)"
if [ "$skip_ppl" = 1 ]; then echo "PASS quality $tag $out (ppl skipped)"; exit 0; fi
gpu-wait run --vram "$vram" --priority 20 --timeout 900 --label "q-$tag-ppl" -- bash -c '"$1" -m "$2" -f "$3" -c 512 --chunks 8 -ngl 99 -fa on -ctk f16 -ctv f16 -t 8 > "$4" 2>&1' \
  _ "$LB/llama-perplexity" "$gguf" "$WIKI" "$out/ppl-llama.log" || die ppl "$out/ppl-llama.log"
grep -q 'Final estimate' "$out/ppl-llama.log" || die ppl "no Final estimate in $out/ppl-llama.log"
ok ppl "$(grep 'Final estimate' "$out/ppl-llama.log")"
echo "PASS quality $tag $out"
