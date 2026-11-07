#!/usr/bin/env bash
# usage: bench/ailab/own-identity.sh OUT        env: DRY=1 (stand-in engines, CPU), SEL, OLD, TMAX, OURS_PORT; QUEUE=stub (dry only: re-exec through a fake queue)
# P4c, a DIAGNOSTIC (no preflight, never a gate verdict): why did ours N=20 differ from the serial arm on 14 of 59 comparable P4 units?
# ONE gpu-wait job, three arms on the subset of bench/ailab/parity_llama.py ownid-select (14 mismatching + 5 control units scored; every round of
# their states runs, so restore points can match):
#   a1  HEAD multi-session engine, serve.sh up N=20, burst            a2  the same binary on a FRESH server, same units (batch nondeterminism)
#   b   HEAD single-session engine, plain baro-serve, burst           (both engines: bench/ailab/build-engines-head.sh, same commit)
# Verdict lines (ownid-compare, comparable = equal timings.cached): a1 vs a2, a1 vs b, and the old d18eba5 engine-main arm vs b.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?usage: own-identity.sh OUT}; dry=${DRY:-0}; export DRY=$dry
case $out in /*) ;; *) out=$PWD/$out ;; esac
GW=$HOME/.local/bin/gpu-wait; self=$(realpath "$0")
sel=${SEL:-.work/ailab/p4c}; old=${OLD:-.work/ailab/p4-full2}; tmax=${TMAX:-24576}; port=${OURS_PORT:-18435}
fwd=(); for k in DRY SEL OLD TMAX OURS_PORT; do if [ -n "${!k+x}" ]; then fwd+=("$k=${!k}"); fi; done
if [ "${GPU_WAITING_ROOM_JOB:-}" = stub ] && [ "$dry" != 1 ]; then echo "FAIL queue: the fake queue marker without DRY=1 would run a real GPU job bare"; exit 1; fi
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ] && [ "${QUEUE:-}" = stub ] && [ "$dry" = 1 ]; then
  exec env -i PATH="$PATH" HOME="$HOME" GPU_WAITING_ROOM_JOB=stub "${fwd[@]}" "$self" "$out"
fi
if [ "$dry" != 1 ] && [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec "$GW" run --timeout 2400 --vram 21 --label ailab-own-identity -- env "${fwd[@]}" "$self" "$out"
fi
mkdir -p "$out"; export LLAMA_ENV=$out/llama.env
pack=${PACK:-.work/ailab/pack-kq}
if [ "$dry" = 1 ]; then
  eng_s=bench/stub-engine.py; eng_m=bench/stub-engine.py; export FAKE_OUT=$out/stub-engine-requests.jsonl BARO_PACK=$pack STUB_CACHED=3569
  dk=(STUB_VRAM=1000000000)
else
  eng_s=.work/ailab/engine-seqs32s2-head; eng_m=.work/ailab/engine-main-head; dk=()
  [ -f .work/ailab/engines-head.txt ] || { echo "FAIL input: no .work/ailab/engines-head.txt (run build-engines-head.sh)"; exit 1; }
  bc=$(sed -n 's/^commit=\([0-9a-f]*\).*/\1/p' .work/ailab/engines-head.txt)
  git diff --quiet "$bc" HEAD -- serve kernels uregex minja || { echo "FAIL input: engine sources changed since the build at $bc"; exit 1; }
  for n in seqs32s2 main; do
    want=$(sed -n "s/^engine-$n-head sha256=//p" .work/ailab/engines-head.txt); got=$(sha256sum ".work/ailab/engine-$n-head" | cut -c1-16)
    [ "$want" = "$got" ] || { echo "FAIL input: engine-$n-head sha $got is not the recorded $want"; exit 1; }
  done
fi
for f in "$sel/scored.txt" "$sel/units" "$old/ours20" "$old/ours1"; do [ -e "$f" ] || { echo "FAIL input: missing $f"; exit 1; }; done
{ echo "gate=own-identity (P4c diagnostic, no preflight) dry=$dry commit=$(git rev-parse --short HEAD) engines_built_at=${bc:-stub} job=${GPU_WAITING_ROOM_JOB:-none} tmax=$tmax"
  echo "engine_seqs=$eng_s sha=$(sha256sum "$eng_s" | cut -c1-16) engine_single=$eng_m sha=$(sha256sum "$eng_m" | cut -c1-16) old_seqs_sha=d9427ef2efb74b6f old_main_sha=15c67b9e7a9fb54f"
  echo "scored: $(wc -l < "$sel/scored.txt") units, subset $(ls "$sel/units" | grep -c ref.json) units"; } | tee "$out/arm.txt"
srvdirs=(); spid=""
cleanup() {
  if [ -n "$spid" ]; then pkill -TERM -P "$spid" || :; kill -TERM "$spid" 2> /dev/null || :; sleep 1; kill -KILL "$spid" 2> /dev/null || :; fi
  for d in "${srvdirs[@]}"; do [ -f "$d/serve.env" ] && bench/ailab/serve.sh down "DIR=${d#"$PWD"/}" > /dev/null 2>&1 || :; done
}
trap cleanup EXIT
PL="python3 bench/ailab/parity_llama.py"
step() { local n=$1; shift; "$@" > "$out/$n.log" 2>&1 || { tail -5 "$out/$n.log"; echo "FAIL $n: see $out/$n.log"; exit 1; }; tail -1 "$out/$n.log"; }
seq_arm() {  # name -> fresh multi-session server, burst, down
  local d=$out/serve-$1; srvdirs+=("$d"); mkdir -p "$d"
  step "up-$1" bench/ailab/serve.sh up QUEUE=none "ENGINE=$eng_s" "${dk[@]}" N=20 "DIR=${d#"$PWD"/}" "TMAX=$tmax" "PORT=$port"
  { echo "arm $1: $(tr '\n' ' ' < "$d/arm.txt" | cut -c1-420)"; } >> "$out/arm.txt"
  step "burst-$1" $PL burst --kind ours --url "http://127.0.0.1:$port" --units "$sel/units" --out "$out/$1"
  bench/ailab/serve.sh down "DIR=${d#"$PWD"/}" "${dk[@]}" 2>&1 | tail -1 | sed "s/^/down $1: /" | tee -a "$out/arm.txt"
}
seq_arm a1
seq_arm a2
FAKE_OUT=${FAKE_OUT:-/dev/null} setsid env BARO_SPEC=0 serve/target/release/baro-serve --engine "$eng_m" --pack "$pack" --port "$port" \
  --engine-env "BARO_TMAX=$tmax" --engine-env BARO_SPEC=0 > "$out/serve-b.log" 2>&1 < /dev/null &
spid=$!
for _ in $(seq 600); do
  kill -0 "$spid" 2> /dev/null || { echo "FAIL up-b: baro-serve died, see $out/serve-b.log"; exit 1; }
  if curl -sf -m 2 "http://127.0.0.1:$port/health" 2> /dev/null | jq -e '.status == "ok"' > /dev/null 2>&1; then break; fi
  sleep 0.5
done
echo "arm b: serial baro-serve engine=$eng_m sha=$(sha256sum "$eng_m" | cut -c1-16) $(curl -s -m 5 "http://127.0.0.1:$port/health" | jq -c '{limits}')" | tee -a "$out/arm.txt"
step burst-b $PL burst --kind ours --url "http://127.0.0.1:$port" --units "$sel/units" --out "$out/b"
pkill -TERM -P "$spid" || :; kill -TERM "$spid" 2> /dev/null || :
for _ in $(seq 40); do kill -0 "$spid" 2> /dev/null || break; sleep 0.5; done
kill -KILL "$spid" 2> /dev/null || :; spid=""
$PL ownid-compare --scored "$sel/scored.txt" --arms "old20=$old/ours20,old1=$old/ours1,a1=$out/a1,a2=$out/a2,b=$out/b" 2>&1 | tee "$out/verdict.txt"
echo "gpu-wait stats: $("$GW" stats --days 1 2> /dev/null | head -3 | tr '\n' ' ' || :)" | tee -a "$out/verdict.txt"
