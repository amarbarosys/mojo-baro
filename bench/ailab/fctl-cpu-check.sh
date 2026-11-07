#!/usr/bin/env bash
# usage: gpu-wait run --room cpu --cores 8 --timeout 1500 -- bench/ailab/fctl-cpu-check.sh UNITS OUT
# CPU check of the P4 forced control (parity_llama.py fctl) on the 2 smallest units of UNITS, one llama-server with 2 slots, 2 pinned
# workers: first with --kv-unified, then one KV per slot (--no-unified). Question: does the one-token control hit the prompt cache?
# A config that does not finish its positions inside the budget (420 s, prefill included) prints "over budget" and the table names it.
# Every model run goes through the queue, CPU too (rules.md 2026-11-07): this script refuses to start outside a gpu-wait job.
set -euo pipefail
cd "$(dirname "$0")/../.."
units=$(realpath "${1:?usage: fctl-cpu-check.sh UNITS OUT}"); out=$(realpath -m "${2:?}")
[ -n "${GPU_WAITING_ROOM_JOB:-}" ] || { echo "FAIL gate: not inside a gpu-wait job (gpu-wait run --room cpu --cores 8 --timeout 1500 -- ...)"; exit 1; }
mkdir -p "$out/units"; export LLAMA_ENV=$out/llama.env
trap 'bench/ailab/llama.sh down > /dev/null 2>&1 || :' EXIT
for u in $(for f in "$units"/*.ref.json; do echo "$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['ref_ids']))" "$f") $f"; done | sort -n | head -2 | cut -d' ' -f2); do
  cp "$u" "$out/units/"
done
n=$(ls "$out/units" | wc -l); [ "$n" = 2 ] || { echo "FAIL input: need 2 units in $units, copied $n"; exit 1; }
echo "units: $(ls "$out/units" | tr '\n' ' ') commit=$(git rev-parse --short HEAD)" | tee "$out/table.txt"
for mode in unified split; do
  flag=""; if [ "$mode" = split ]; then flag="--no-unified"; fi
  bench/ailab/llama.sh up --ngl 0 --parallel 2 $flag --port 18462 > "$out/up-$mode.log" 2>&1 || { echo "FAIL up-$mode: see $out/up-$mode.log"; exit 1; }
  t0=$(date +%s)
  if python3 bench/ailab/parity_llama.py fctl --url http://127.0.0.1:18462 --units "$out/units" --out "$out/fctl-$mode" --workers 2 --budget 420 > "$out/fctl-$mode.log" 2>&1; then
    echo "$mode: $(tail -1 "$out/fctl-$mode.log" | cut -c1-160)" | tee -a "$out/table.txt"
  else
    echo "$mode: over budget or failed after $(( $(date +%s) - t0 )) s: $(tail -1 "$out/fctl-$mode.log" | cut -c1-140)" | tee -a "$out/table.txt"
  fi
  bench/ailab/llama.sh down > /dev/null
done
echo "PASS fctl-cpu-check: table in $out/table.txt"
