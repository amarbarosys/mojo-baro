#!/usr/bin/env bash
# usage: bench/ref-gpu-check.sh GGUF DENSE_DIR OUT
# Can llama.cpp's reference arm run on the GPU? dense-run.sh takes it from llama-server on the CPU (-ngl 0, f32 KV,
# no flash attention; GPU f16 KV + FA was 0.7 relL2 off f64). This serves the same gguf on the GPU with f32 KV and no
# FA, asks for the same 64 greedy ids per prompt, and compares them token for token with DENSE_DIR/<p>.llama-tokens.txt
# from a CPU run. PASS = equal on every prompt; then the GPU arm may replace the CPU arm. Prints the wall time per arm.
set -euo pipefail
cd "$(dirname "$0")/.."
gguf=$1 dir=$2 out=$3 port=${PORT:-8097} ngl=${NGL:-99} par=${PAR:-1}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ] && [ "$ngl" != 0 ]; then exec gpu-wait run --vram 6 --timeout 900 -- env NGL="$ngl" PAR="$par" "$0" "$@"; fi
mkdir -p "$out"
srv=$([ "$ngl" = 0 ] && echo ~/llama.cpp/build/bin/llama-server || echo ~/Projects/imports/llama.cpp/build/bin/llama-server)
"$srv" -m "$gguf" -c 16384 -ngl "$ngl" -fa off -np "$par" -t 16 -ctk f32 -ctv f32 -b 2048 -ub 512 -lv 4 \
  --host 127.0.0.1 --port "$port" > "$out/llama-server.log" 2>&1 &
pid=$!; trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1 && break; kill -0 $pid || { echo "FAIL server: $(tail -2 "$out/llama-server.log")"; exit 1; }; sleep 1; done
[ "$ngl" = 0 ] || grep -q -- "- ROCm0 " "$out/llama-server.log" || { echo "FAIL readback: server has no ROCm device"; exit 1; }
t0=$(date +%s.%N); same=0; n=0
ask() { local p=$1 ids; ids=$(tr -s '\n' ',' < "$dir/$p.ids" | sed 's/,$//')
  curl -s "http://127.0.0.1:$port/completion" -H 'Content-Type: application/json' \
    -d "{\"prompt\": [$ids], \"n_predict\": 64, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"return_tokens\": true}" \
    | python3 -c 'import sys,json; print(" ".join(str(t) for t in json.load(sys.stdin)["tokens"]))' > "$out/$p.gpu-tokens.txt"; }
i=0; for ref in "$dir"/p*.llama-tokens.txt; do ask "$(basename "$ref" .llama-tokens.txt)" & i=$((i + 1)); [ $((i % par)) = 0 ] && wait; done; wait
for ref in "$dir"/p*.llama-tokens.txt; do
  p=$(basename "$ref" .llama-tokens.txt)
  n=$((n + 1)); if cmp -s "$ref" "$out/$p.gpu-tokens.txt"; then same=$((same + 1)); else
    echo "$p first diff at token $(paste -d' ' <(tr ' ' '\n' < "$ref") <(tr ' ' '\n' < "$out/$p.gpu-tokens.txt") | awk '$1 != $2 { print NR - 1; exit }')"; fi
done
echo "reference ngl=$ngl par=$par: $same/$n prompts equal to the CPU reference, $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }') s for $n prompts" | tee "$out/summary.txt"
[ "$same" = "$n" ] && echo PASS || { echo "FAIL: GPU reference differs"; exit 1; }
