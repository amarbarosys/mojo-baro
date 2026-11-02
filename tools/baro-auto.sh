#!/usr/bin/env bash
# One command from a GGUF to a gated, baked model, or a named refusal. usage: tools/baro-auto.sh MODEL.gguf [OUTDIR]
# Baked file: tools/baro verify. Source file: model-import with the route from its arch (model-import bakes spark only; it gates the others).
set -euo pipefail
cd "$(dirname "$0")/.."
f=$(realpath "${1:?usage: baro-auto MODEL.gguf [OUT]}"); out=$(dirname "$f")
kv=$(gguf-kv "$f" 2>/dev/null || true)
a=$(sed -n "s/^general.architecture *'\(.*\)'\$/\1/p" <<<"$kv")
[ -n "$a" ] || { echo "FAIL read: no architecture in $f"; exit 1; }
if grep -q '^baro.kernel.arch' <<<"$kv"; then
  env BARO_TMAX=16384 tools/baro verify "$f"; exit
fi
case $a in
  qwen4exp) echo "FAIL route: qwen4exp has no import path, use its q4x gates"; exit 1;;
  qwen35) r=qwythos;; qwen35moe) r=qwen35moe;; *) r=spark;;
esac
n=$(basename "$f" .gguf); exec model-import "$n" --arch "$r" --out "${2:-$out/auto}" --gguf "$f"
