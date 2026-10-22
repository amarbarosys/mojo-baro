#!/usr/bin/env bash
# Import and gate MiniCPM5-2B, vibethinker-1.5b and Qwen3.8-27B-OBLITERATED (bench/import3-protocol.md).
# usage: bench/import3.sh    (queues its own gpu-wait jobs; run in the background)
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "FAIL $1: $2"; exit 1; }
M=~/Models; O=.work/import3
for spec in "minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf" "vibethinker-1.5b-gguf/vibethinker-1.5b-Q4_K_M.gguf"; do
  d=$(dirname "$spec")
  ~/iTools/bin/model-import "local/$d" --arch spark --gguf "$M/$spec" --out "$M/$d" > "$O/$d.import.log" 2>&1 \
    && echo "PASS import $d" || echo "FAIL import $d: $(grep -m1 '^FAIL' "$O/$d.import.log")"
done
eng=.work/crew/engine-kv8-fix2
[ -f "$O/obl-pack/index.txt" ] || fail pack "no $O/obl-pack/index.txt (see $O/obl-pack.log)"
echo "engine_sha=$(sha256sum "$eng" | cut -c1-16) window=16384"
gpu-wait run --timeout 3600 -- bash -c "cd $PWD && env BARO_TMAX=16384 bench/llama-agree.sh $eng .work/bake27/verify3/pack $M/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF/OrcaSAQ-2-27B-Uncensored.gguf $O/orca-ctl 20 64 && env BARO_TMAX=16384 bench/llama-agree.sh $eng $O/obl-pack $M/qwen3.8-27b-obliterated-q4_K_M/Qwen3.8-27B-OBLITERATED.Q4_K_M.gguf $O/obl 20 64" \
  > "$O/agree27.log" 2>&1 || echo "FAIL agree27: see $O/agree27.log"
python3 - "$O/orca-ctl/results.txt" "$O/obl/results.txt" <<'PY'
import statistics, sys
def read(p):
    v = [100.0 * int(a) / int(b) for a, b in (l.split()[1].split("/") for l in open(p).read().splitlines()[1:])]
    return statistics.median(v), min(v), len(v)
cm, cn, ck = read(sys.argv[1]); om, on, ok = read(sys.argv[2])
good = ok == 20 and ck == 20 and om >= cm - 3 and on >= cn - 5
print(f"{'PASS' if good else 'FAIL'} obliterated: median {om:.2f} min {on:.2f} ({ok} prompts) vs control median {cm:.2f} min {cn:.2f} ({ck})")
sys.exit(0 if good else 1)
PY
