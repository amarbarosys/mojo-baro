#!/usr/bin/env bash
# Agreement gate for the TurboFCFusion 27B MTP Q4_K_M import, built with Mojo 1.2 (../kinestride/.venv),
# OrcaSAQ-2-27B as the same-job control; bars as bench/import3-protocol.md: median >= control - 3, min >= control - 5.
# usage: bench/turbo27-gate.sh    (queues its own gpu-wait job; run in the background)
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "FAIL $1: $2"; exit 1; }
O=.work/turbo27; M=~/Models; mkdir -p "$O"
mojo=../kinestride/.venv/bin/mojo; "$mojo" --version | grep -q '^Mojo 1\.2' || fail toolchain "not Mojo 1.2"
eng=$O/engine-12
pack=$(echo ~/.cache/baro/qwen35-eec459db896e8bc6/packs/bc7a6cf2*)
gguf=$(echo $M/qwen3.8-27b-turbo-fcf-mtp-q4_K_M/*.gguf)
ctlp=.work/bake27/verify3/pack; ctlg=$M/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF/OrcaSAQ-2-27B-Uncensored.gguf
"$mojo" build --target-accelerator gfx1100 serve/engine.mojo -I . -I kernels -I serve \
  -D BARO_MODEL=qwen35 -D BARO_H=5120 -D BARO_N_LAYERS=64 -D BARO_NQH=24 -D BARO_FFN=17408 -D BARO_SSM_NH_V=48 -D BARO_YARN=0 \
  -D BARO_SEQ_CAP=1 -D BARO_SLOTS=4 -D BARO_DOT_UNROLL=2 -o "$eng" > "$O/build.log" 2>&1 || fail build "see $O/build.log"
echo "engine_sha=$(sha256sum "$eng" | cut -c1-16) toolchain=$("$mojo" --version) window=16384"
gpu-wait run --timeout 3600 -- bash -c "cd $PWD && env BARO_TMAX=16384 bench/llama-agree.sh $eng $ctlp $ctlg $O/ctl 20 64 && env BARO_TMAX=16384 bench/llama-agree.sh $eng $pack $gguf $O/new 20 64" > "$O/agree.log" 2>&1 || fail agree "see $O/agree.log"
python3 - "$O/ctl/results.txt" "$O/new/results.txt" <<'PY'
import statistics, sys
def read(p):
    v = [100.0 * int(a) / int(b) for a, b in (l.split()[1].split("/") for l in open(p).read().splitlines()[1:])]
    return statistics.median(v), min(v), len(v)
cm, cn, ck = read(sys.argv[1]); om, on, ok = read(sys.argv[2])
good = ok == 20 and ck == 20 and om >= cm - 3 and on >= cn - 5
print(f"{'PASS' if good else 'FAIL'} turbo27: median {om:.2f} min {on:.2f} ({ok} prompts) vs control median {cm:.2f} min {cn:.2f} ({ck})")
sys.exit(0 if good else 1)
PY
