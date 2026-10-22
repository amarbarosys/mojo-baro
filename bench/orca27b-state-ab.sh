#!/usr/bin/env bash
# usage: bench/orca27b-state-ab.sh OUTDIR [ENGINE]
# Prefix reuse on the 27B: save the state at an 8192-token prefix P, then decode P+Q from the saved
# state and from cold (twice, for the noise floor). Reports prefill seconds, tok/s_gen and identity.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 eng=${2:-.work/bake27/engine-lean}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 21 --timeout 1800 --label orca27b-state-ab -- "$0" "$@"
fi
mkdir -p "$out"
pack=.work/bake27/verify3/pack tmax=8448
p=bench/prefill-prompts/p8192.tokens
pq="$out/pq.tokens"; p1="$out/p1.tokens"
q=$(cat bench/prefill-prompts/p0032.tokens | cut -d' ' -f1-16)
np=$(wc -w < "$p")
{ cat "$p"; printf ' %s' "$q"; } > "$pq"
{ cat "$p"; printf ' %s' "$(awk '{print $('"$np"'+1)}' "$pq")"; } > "$p1"
run() { # name prompt extra-env...
  local n=$1 pr=$2; shift 2
  for _ in $(seq 60); do [ "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" -lt 1500000000 ] && break; sleep 1; done
  env BARO_PACK=$pack BARO_TMAX=$tmax BARO_PROMPT=$pr BARO_MEGA=1 BARO_SPEC=1 BARO_EMBD_HOST=1 "$@" "$eng" > "$out/$n.log" 2>&1
  grep -q 'mega fail word: 0' "$out/$n.log" || { echo "FAIL $n: fail word"; exit 1; }
}
run save "$p1" BARO_STATE_SAVE="$out/p.state"
run cold1 "$pq"
run load "$pq" BARO_STATE_LOAD="$out/p.state"
run cold2 "$pq"
grep -q "cached: $np " "$out/load.log" || { echo "VOID: loaded state not reused"; grep -h 'cached:' "$out/load.log"; exit 3; }
for n in cold1 load cold2; do
  echo "$n $(grep -h 'prefill_s' $out/$n.log | sed 's/.*prefill_s: *\([0-9.]*\).*/prefill_s \1/') $(grep -h 'tok/s_gen' $out/$n.log | sed 's/.*tok\/s_gen: *//')"
done
g() { grep '^GENERATED' "$out/$1.log"; }
[ "$(g cold1)" = "$(g cold2)" ] && echo "cold1==cold2" || echo "cold1!=cold2 (noise)"
[ "$(g cold1)" = "$(g load)" ] && echo "load==cold1" || echo "load!=cold1"
[ "$(g cold2)" = "$(g load)" ] && echo "load==cold2" || echo "load!=cold2"
ls -l "$out/p.state" | awk '{printf "state file %.0f MB\n",$5/1e6}'
