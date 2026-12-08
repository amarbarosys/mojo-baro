#!/usr/bin/env bash
# Teacher-forced agreement of one pack against the llama.cpp CPU reference ids, ONE resident engine, one request per prompt.
# usage: .work/nerkyor/agree.sh ENGINE PACK REFDIR OUTDIR [PROMPT_GLOB]
#   REFDIR holds pNN-*.llama.txt (ref-llama.sh). PROMPT_GLOB default 'bench/mtp-prompts/p[0-9][0-9]-*.tokens'.
#   Self-queues under gpu-wait (--vram 20 --timeout 1200); inside the job it runs the engine with BARO_SPEC=0 BARO_TMAX=16384.
#   Prints one row per prompt (agree/n, pct) then median and min; exit 1 on any void (NOT-RESIDENT, missing agreement line,
#   TMAX or pack-kind read-back wrong). The verdict against the bar is read from the prereg, not computed here.
set -euo pipefail
cd "$(dirname "$0")/../.."
usage="usage: .work/nerkyor/agree.sh ENGINE PACK REFDIR OUTDIR [PROMPT_GLOB]"
eng=$(realpath "${1:?$usage}"); pack=$(realpath "${2:?$usage}"); ref=$(realpath "${3:?$usage}"); out=$(realpath -m "${4:?$usage}")
glob=${5:-bench/mtp-prompts/p[0-9][0-9]-*.tokens}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --vram 20 --timeout 1200 --label nerkyor-agree -- "$0" "$@"
fi
. bench/min16k.sh; min16k 16384 16000
mkdir -p "$out"
q4=False; grep -q ' q4 ' "$pack/index.txt" && q4=True
mapfile -t files < <(ls $glob)
((${#files[@]})) || { echo "FAIL setup: glob matched nothing"; exit 1; }
: > "$out/reqs.jsonl"; : > "$out/order.txt"
i=0
for tf in "${files[@]}"; do
  i=$((i+1)); p=$(basename "$tf" .tokens)
  [ -s "$ref/$p.llama.txt" ] || { echo "FAIL setup: no reference ids $ref/$p.llama.txt"; exit 1; }
  ids=$(tr -s ' \n' ',,' < "$tf" | sed 's/,$//'); fids=$(tr -s ' \n' ',,' < "$ref/$p.llama.txt" | sed 's/,$//')
  jq -nc --argjson id "$i" --argjson prompt "[$ids]" --argjson force "[$fids]" \
    '{id:$id, prompt:$prompt, n:($force|length), spec:false, temperature:0, force:$force}' >> "$out/reqs.jsonl"
  echo "$p" >> "$out/order.txt"
done
echo "engine=$eng sha=$(sha256sum "$eng" | cut -c1-16) pack=$pack q4=$q4 prompts=${#files[@]} job=${GPU_WAITING_ROOM_JOB} load=$(cut -d' ' -f1 /proc/loadavg)" | tee "$out/arm.txt"
env BARO_SERVE=1 BARO_SPEC=0 BARO_TMAX=16384 BARO_PACK="$pack" "$eng" < "$out/reqs.jsonl" > "$out/engine.log" 2> "$out/engine.err" \
  || { echo "FAIL engine: exit $?, see $out/engine.log $out/engine.err"; exit 1; }
grep -q 'TMAX: 16384 ' "$out/engine.log" || { echo "FAIL readback: TMAX 16384 not in the engine log"; exit 1; }
grep -q "pack q4 trunk: $q4" "$out/engine.log" || { echo "FAIL readback: pack q4 trunk != $q4"; exit 1; }
grep -q 'BARO_SPEC: *False\|BARO_SPEC=0\|spec_k":0' "$out/engine.log" || echo "note: no BARO_SPEC read-back line found (forced requests run non-spec by protocol)"
! grep -q 'NOT-RESIDENT' "$out/engine.log" || { echo "FAIL void: NOT-RESIDENT, tokens invalid"; exit 1; }
mapfile -t ag < <(grep -oE '^forced agreement: [0-9]+ / [0-9]+' "$out/engine.log" | grep -oE '[0-9]+ / [0-9]+' | tr -d ' ')
[ "${#ag[@]}" -eq "${#files[@]}" ] || { echo "FAIL void: ${#ag[@]} agreement lines for ${#files[@]} prompts"; exit 1; }
echo "prompt agree pct" > "$out/results.txt"
j=0
while read -r p; do
  a=${ag[$j]}; j=$((j+1)); echo "$p $a $(awk -v a="${a%/*}" -v n="${a#*/}" 'BEGIN{printf "%.4f", a/n}')" >> "$out/results.txt"
done < "$out/order.txt"
cat "$out/results.txt"
awk 'NR>1{v[NR-1]=$3} END{n=NR-1; for(i=1;i<=n;i++)for(k=i+1;k<=n;k++)if(v[k]<v[i]){t=v[i];v[i]=v[k];v[k]=t}; m=(n%2)?v[(n+1)/2]:(v[n/2]+v[n/2+1])/2; printf "median %.4f min %.4f over %d prompts\n", m, v[1], n}' "$out/results.txt" | tee "$out/summary.txt"
echo "PASS agree $out"
