#!/usr/bin/env bash
# CPU llama.cpp greedy reference for model A: 64 ids per mtp-prompt, forced-agreement input for the engine arms.
# usage: .work/nerkyor/ref-llama.sh OUTDIR [N_TOKENS]    (no GPU: -ngl 0; cached by refcache, key = gguf sha + llama.cpp commit + prompts + N)
# writes OUTDIR/pNN-*.llama.txt (space-separated ids, the BARO_FORCE format) and OUTDIR/ref.tsv
set -euo pipefail
cd "$(dirname "$0")/../.."
A=$HOME/Models/qwen38-27b-nerkyor-coder-q4lynn/Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP.gguf
LB=$HOME/llama.cpp/build/bin/llama-server
out=$(realpath -m "${1:?usage: ref-llama.sh OUTDIR [N_TOKENS]}"); nt=${2:-64}
mkdir -p "$out"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
gen() {
  "$LB" -m "$A" -c 16384 -ngl 0 -t 12 --host 127.0.0.1 --port "$port" > "$out/llama-server.log" 2>&1 &
  lpid=$!
  trap 'kill "$lpid" 2>/dev/null || true; wait "$lpid" 2>/dev/null || true' EXIT
  for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; kill -0 "$lpid" 2>/dev/null || { echo "FAIL llama: server exited, see $out/llama-server.log"; exit 1; }; sleep 1; done
  curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "FAIL llama: never healthy"; exit 1; }
  : > "$out/ref.tsv"
  for tf in bench/mtp-prompts/p[0-9][0-9]-*.tokens; do
    p=$(basename "$tf" .tokens)
    ids=$(tr -s ' \n' ',,' < "$tf" | sed 's/,$//')
    toks=$(curl -sf "http://127.0.0.1:$port/completion" -H 'Content-Type: application/json' \
      -d "{\"prompt\": [$ids], \"n_predict\": $nt, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"return_tokens\": true}" \
      | jq -r '.tokens | map(tostring) | join(" ")') || { echo "FAIL llama: $p bad /completion response"; exit 1; }
    [ -n "$toks" ] || { echo "FAIL llama: $p empty tokens"; exit 1; }
    printf '%s\t%s\n' "$p" "$toks" >> "$out/ref.tsv"
    echo "ref $p $(wc -w <<<"$toks") ids"
  done
}
gsha=5e2a1784298f696cb38f063962da0ad4acd1fd020c6e7c6e520df54acf8f57eb
psha=$(cat bench/mtp-prompts/p[0-9][0-9]-*.tokens | sha256sum | cut -c1-16)
~/iTools/dev/refcache/refcache.sh --key "llama.cpp $(git -C "$HOME/llama.cpp" rev-parse --short HEAD) cpu ngl0 n$nt gguf $gsha prompts $psha" \
  --out "$out/ref.tsv" -- bash -c "$(declare -f gen); A='$A' LB='$LB' out='$out' nt='$nt' port='$port'; gen" 2>&1 \
  || { echo "FAIL refcache: see above"; exit 1; }
n=0
while IFS=$'\t' read -r p toks; do echo "$toks" > "$out/$p.llama.txt"; n=$((n+1)); done < "$out/ref.tsv"
[ "$n" -ge 20 ] || { echo "FAIL ref: only $n prompts"; exit 1; }
echo "PASS ref-llama $n prompts x $nt ids -> $out"
