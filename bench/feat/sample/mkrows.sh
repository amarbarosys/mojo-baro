#!/usr/bin/env bash
# usage: bench/feat/sample/mkrows.sh ENGINE PACK OUTDIR   (run as ONE gpu-wait job; gpu-wait drops env, so the engine env is set inside)
# Real decode logits rows for kernels/test_logit_shape: three mtp-prompts (water, python-fib, story: different
# entropy), 40 sampled steps each with a tiny presence penalty (which routes the step through the dump path:
# BARO_DUMP_LOGITS_DIR writes the raw pre-penalty row of every step). Keeps steps 0, 10, 25, 39 of each prompt
# as OUTDIR/<prompt>-sNN.bin (VOCAB float32 each). Fixed-length id runs, window 16384 (bench/min16k.sh exemption).
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ $# -eq 3 ] || { echo "FAIL args: ENGINE PACK OUTDIR"; exit 1; }
eng=$(realpath "$1"); pack=$(realpath "$2"); out=$(realpath -m "$3")
mkdir -p "$out"
for p in p01-water p02-python-fib p03-story; do
  d="$out/dump-$p"; rm -rf "$d"; mkdir -p "$d"
  printf '{"id":1,"prompt":[%s],"n":40,"temperature":0.7,"seed":1,"presence_penalty":0.001,"spec":false}\n' "$(tr -s ' \n' ',,' < bench/mtp-prompts/$p.tokens | sed 's/,$//')" > "$d/req.jsonl"
  env BARO_PACK="$pack" BARO_SERVE=1 BARO_TMAX=16384 BARO_SPEC=0 BARO_DUMP_LOGITS_DIR="$d" "$eng" < "$d/req.jsonl" > "$d/log.txt" 2>&1 || { echo "FAIL $p: engine exit, see $d/log.txt"; exit 1; }
  grep -q '"done": *true' "$d/log.txt" || { echo "FAIL $p: no done line, see $d/log.txt"; exit 1; }
  for s in 0 10 25 39; do
    [ -s "$d/row-$s.bin" ] || { echo "FAIL $p: row-$s.bin missing"; exit 1; }
    cp "$d/row-$s.bin" "$out/$p-s$(printf %02d $s).bin"
  done
  rm -rf "$d"
done
ls -l "$out"/*.bin | awk '{print $5, $9}'
echo "PASS mkrows: $(ls "$out"/*.bin | wc -l) rows"
