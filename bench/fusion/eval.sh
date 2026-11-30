#!/usr/bin/env bash
# usage: gpu-wait run --timeout S --vram 14 --mem 8 -- bench/fusion/eval.sh OUTDIR ARMFILE...
# Quality arms of docs/plans/2026-11-30-fusion-program.md through baro-serve --parallel 8 (the user path).
# One server for every arm (arm identity = the arm file + the read-back below). Per arm, per item: k member
# requests in flight together, one fuse group per item (k = 1: plain request, no fuse fields; vote=1: k plain
# sampled requests, the scorer votes). Items: first N of each task, fixed order.
#   ARMFILE lines: name=S  mode=0..3  alpha=F  think=true|false  temp=F  vote=0|1  member=W|SYSTEM TEXT (k lines)
# Env: ENGINE, PACK, TASKS ("gsm8k arc"), N (items per task, 30), MAXTOK (16000), SCORE (.work/fusion-score).
# Writes OUTDIR/arm.txt, OUTDIR/<arm>/<task>/<idx>.<member>.txt, OUTDIR/<arm>/<task>/gold.tsv, OUTDIR/table.tsv.
set -euo pipefail
[ $# -ge 2 ] || { echo "FAIL usage: eval.sh OUTDIR ARMFILE..."; exit 1; }
cd "$(dirname "$0")/../.."
out=$1; shift; mkdir -p "$out"
engine=${ENGINE:-.work/engine-fuse8}; pack=${PACK:-$HOME/.cache/baro/ornith-1.5-9b/packs/kq}
tasks=${TASKS:-gsm8k arc}; nitems=${N:-30}; maxtok=${MAXTOK:-16000}; score=${SCORE:-.work/fusion-score}
server=serve/target/release/baro-serve; port=18462; rows=8
[ "$maxtok" -ge 16000 ] || { echo "FAIL floor: max_tokens $maxtok < 16000"; exit 1; }
for f in "$engine" "$pack/identity.json" "$server" "$score" "$@"; do [ -e "$f" ] || { echo "FAIL arm: missing $f"; exit 1; }; done
gsm=$HOME/Models/datasets/gsm8k/main/test.jsonl; arc=$HOME/Models/datasets/bench/arc-challenge_test.jsonl
items() {  # task -> idx \t gold \t question (single line, JSON string)
  case $1 in
  gsm8k) head -n "$nitems" "$gsm" | jq -r --arg s "Solve the problem. End your reply with a line 'Answer: <number>'." \
      '[(input_line_number|tostring), (.answer|split("#### ")[1]|gsub(",";"")), ((.question + "\n\n" + $s)|tojson)]|@tsv' ;;
  arc) head -n "$nitems" "$arc" | jq -r --arg s "End your reply with a line 'Answer: <letter>'." \
      '[(input_line_number|tostring), .answerKey, ((.question + "\n" + ([.choices.label, .choices.text]|transpose|map(.[0]+". "+.[1])|join("\n")) + "\n\n" + $s)|tojson)]|@tsv' ;;
  *) echo "FAIL task: $1" >&2; return 1 ;;
  esac
}
pid=""
stop() { [ -z "$pid" ] && return 0; kill -- -"$pid" 2>/dev/null || true; sleep 2; kill -9 -- -"$pid" 2>/dev/null || true; pid=""; }
trap stop EXIT
{ echo "date=$(date -Is) head=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- serve kernels bench/fusion | wc -l)"
  echo "engine=$engine sha=$(sha256sum "$engine" | cut -c1-16) server_sha=$(sha256sum "$server" | cut -c1-16) score_sha=$(sha256sum "$score" | cut -c1-16)"
  echo "pack=$pack $(jq -c '{source, pack_sha256}' "$pack/identity.json" | head -c 300)"
  echo "tasks=$tasks n=$nitems max_tokens=$maxtok"; for a in "$@"; do echo "armfile=$a sha=$(sha256sum "$a" | cut -c1-16)"; done; } > "$out/arm.txt"
BARO_SPEC=0 setsid "$server" --engine "$engine" --pack "$pack" --port "$port" --parallel $rows --kv-pool 3 \
  --engine-env BARO_TMAX=20480 --engine-env BARO_SPEC=0 > "$out/serve.log" 2>&1 & pid=$!
h=""
for _ in $(seq 600); do h=$(curl -sf "http://127.0.0.1:$port/health" 2>/dev/null || true); [[ $h == *'"ok"'* ]] && break
  kill -0 "$pid" 2>/dev/null || { echo "FAIL start: server died"; tail -20 "$out/serve.log"; exit 1; }; sleep 0.5; done
[[ $h == *'"ok"'* ]] || { echo "FAIL start: no /health in 300 s"; exit 1; }
echo "health=$(jq -c .limits <<<"$h")" >> "$out/arm.txt"
[ "$(jq -r .limits.tmax <<<"$h")" -ge 16384 ] || { echo "FAIL arm: tmax below 16384"; exit 1; }
printf 'arm\ttask\tn\tcorrect\tacc\twall_s\tgen_tokens\n' > "$out/table.tsv"
member_req() {  # dir idx j question system weight group k  (globals: mode alpha think temp vote)
  local f=$1/$2.$3 fz=""
  [ "$8" -gt 1 ] && [ "$vote" = 0 ] && fz=",\"fuse_group\":$7,\"fuse_k\":$8,\"fuse_w\":$6,\"fuse_mode\":$mode,\"fuse_alpha\":$alpha"
  local sys=""; [ -n "$5" ] && sys="{\"role\":\"system\",\"content\":$(jq -Rn --arg s "$5" '$s')},"
  local seed=""; [ "$vote" = 1 ] && seed=",\"seed\":$((1000 + $3))"
  curl -sf --max-time 3600 "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"messages\":[${sys}{\"role\":\"user\",\"content\":$4}],\"max_tokens\":$maxtok,\"temperature\":$temp${seed}${fz},\"chat_template_kwargs\":{\"enable_thinking\":$think}}" \
    > "$f.json" || { echo "request failed" > "$f.txt"; return 0; }
  jq -r '.choices[0].message.content // ("ERROR " + (.error|tostring))' "$f.json" > "$f.txt"
}
group=0
for a in "$@"; do
  name=""; mode=0; alpha=0.5; think=false; temp=0; vote=0; ws=(); ss=()
  while IFS= read -r line; do
    case $line in
    name=*) name=${line#name=} ;; mode=*) mode=${line#mode=} ;; alpha=*) alpha=${line#alpha=} ;;
    think=*) think=${line#think=} ;; temp=*) temp=${line#temp=} ;; vote=*) vote=${line#vote=} ;;
    member=*) m=${line#member=}; ws+=("${m%%|*}"); ss+=("${m#*|}") ;;
    esac
  done < "$a"
  k=${#ws[@]}; [ -n "$name" ] && [ "$k" -ge 1 ] && [ "$k" -le $rows ] || { echo "FAIL armfile $a: name and 1..$rows members"; exit 1; }
  par=$((rows / k)); echo "arm $name k=$k mode=$mode alpha=$alpha think=$think temp=$temp vote=$vote par=$par" >> "$out/arm.txt"
  for t in $tasks; do
    d=$out/$name/$t; mkdir -p "$d"; items "$t" > "$d/items.tsv"; cut -f1,2 "$d/items.tsv" > "$d/gold.tsv"
    t0=$(date +%s); inflight=0; rq=()
    # wait on the request PIDs only: a bare `wait` also waits for the background server and never returns
    while IFS=$'\t' read -r idx gold q; do
      group=$((group + 1))
      for j in $(seq 0 $((k - 1))); do member_req "$d" "$idx" "$j" "$q" "${ss[$j]}" "${ws[$j]}" "$group" "$k" & rq+=($!); done
      inflight=$((inflight + 1)); if [ "$inflight" -ge "$par" ]; then wait "${rq[@]}"; rq=(); inflight=0; fi
    done < "$d/items.tsv"
    [ ${#rq[@]} -gt 0 ] && wait "${rq[@]}"; rq=()
    wall=$(( $(date +%s) - t0 ))
    gen=$(cat "$d"/*.0.json 2>/dev/null | jq -s '[.[].usage.completion_tokens // 0] | add')
    res=$("$score" "$d" "$t" "$k" "$vote") || { echo "FAIL score: $name $t"; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$t" "$res" "$wall" "$gen" >> "$out/table.tsv"
    echo "arm $name $t: $res wall_s=$wall"
  done
done
errs=$(grep -c "fuse_group needs\|ERROR" "$out/serve.log" || true); echo "engine fuse refusals/errors in log: $errs" >> "$out/arm.txt"
column -t "$out/table.tsv"
echo "PASS eval.sh: $(($(wc -l < "$out/table.tsv") - 1)) arm x task rows"
