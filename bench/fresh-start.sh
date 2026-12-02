#!/usr/bin/env bash
# fresh-start.sh MODEL.gguf [REV]: the README quick start on a fresh clone, as a stranger meets it.
# Clones REV (default HEAD) into .work/fresh/<rev>, then: uv sync, tools/baro doctor, cargo build of the front,
# and bench/plain-serve-check.sh (serve the plain GGUF with an empty cache, one chat, reply must be right).
# GPU part: run the whole script under gpu-wait:
#   gpu-wait run --timeout 1800 --vram 8 --mem 16 -- bench/fresh-start.sh ~/Models/X.gguf
# Prints the seconds of every step: the time to first token a new user waits.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
model=$(readlink -f "${1:?usage: fresh-start.sh MODEL.gguf [REV]}"); rev=${2:-HEAD}
sha=$(git -C "$here" rev-parse --short "$rev")
dir=$here/.work/fresh/$sha
[ ! -e "$dir" ] || mv "$dir" "$dir.old.$(date +%s)"
mkdir -p "$(dirname "$dir")"
step() { local n=$1; shift; local t0; t0=$(date +%s); "$@" > "$dir.$n.log" 2>&1 || { tail -15 "$dir.$n.log"; echo "FAIL $n: see $dir.$n.log"; exit 1; }; echo "step $n: $(( $(date +%s) - t0 )) s"; }
T0=$(date +%s)
step clone git clone -q --no-hardlinks "$here" "$dir"
git -C "$dir" checkout -q "$sha"
cd "$dir"
# gpu-wait jobs get no login env: the user's default install dirs go back on PATH
export PATH=$PATH:$HOME/.cargo/bin:$HOME/.local/bin
step uv-sync uv sync --frozen
step cargo cargo build --release --manifest-path serve/Cargo.toml
step doctor tools/baro doctor
step serve-chat env BARO_CACHE="$dir/.cache-baro" bench/plain-serve-check.sh "$model" 18432
grep -E '^(reply|PASS)' "$dir.serve-chat.log"
echo "PASS fresh-start $sha $(basename "$model") clone_to_first_token_s=$(( $(date +%s) - T0 ))"
