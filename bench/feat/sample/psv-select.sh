#!/usr/bin/env bash
# usage: gpu-wait run --timeout 3000 --vram 14 --mem 12 -- bench/feat/sample/psv-select.sh OUTDIR
# Lane features item 9, "pick biases on validation": S candidate psv seeds are scored one by one on DEV items
# (a one-member fuse group, so the request takes the biased row and the same sampler path), the K best by dev accuracy
# are written to OUTDIR/chosen-seeds.txt, and HELD-OUT items judge three arms with K members each:
#   psv-vote   the chosen seeds, psv_scale SCALE, fuse_mode 4 (vote)
#   plain-vote K unbiased sampled members, majority by the scorer (bench/fusion/score.mojo VOTE=1)
#   single     one unbiased greedy member
# No bar: the table is reported as measured (prereg.md). Items: gsm8k first NDEV (dev) and the next NTEST (held out).
# Env: ENGINE (a BARO_SEQ_CAP >= 8 build), PACK, SERVER (a baro-serve that forwards psv_scale and psv_seed), SCORE
# (.work/fusion-score), S (8), K (3), SCALE (1.0), NDEV (16), NTEST (30), MAXTOK (16000).
set -euo pipefail
[ $# -eq 1 ] || { echo "FAIL usage: psv-select.sh OUTDIR"; exit 1; }
cd "$(dirname "$0")/../../.."
out=$1; mkdir -p "$out"
engine=${ENGINE:?FAIL env: ENGINE (BARO_SEQ_CAP >= 8 build)}; pack=${PACK:?FAIL env: PACK}; server=${SERVER:?FAIL env: SERVER}
score=${SCORE:-.work/fusion-score}; S=${S:-8}; K=${K:-3}; SCALE=${SCALE:-1.0}; NDEV=${NDEV:-16}; NTEST=${NTEST:-30}; maxtok=${MAXTOK:-16000}; port=18463
[ "$maxtok" -ge 16000 ] || { echo "FAIL floor: max_tokens $maxtok < 16000"; exit 1; }
for f in "$engine" "$pack/identity.json" "$server" "$score"; do [ -e "$f" ] || { echo "FAIL missing $f"; exit 1; }; done
gsm=$HOME/Models/datasets/gsm8k/main/test.jsonl
items() {  # from to -> idx<TAB>gold<TAB>question as a JSON string
  sed -n "$1,$2p" "$gsm" | jq -r --arg s "Solve the problem. End your reply with a line 'Answer: <number>'." \
    '[(.question|length|tostring), (.answer|split("#### ")[1]|gsub(",";"")), ((.question + "\n\n" + $s)|tojson)]|@tsv' | awk -F'\t' -v o="$1" '{ printf "%d\t%s\t%s\n", o + NR - 1, $2, $3 }'
}
pid=""; stop() { [ -z "$pid" ] && return 0; kill -- -"$pid" 2>/dev/null || true; sleep 2; kill -9 -- -"$pid" 2>/dev/null || true; pid=""; }
trap stop EXIT
setsid "$server" --engine "$engine" --pack "$pack" --port $port --parallel 8 --kv-pool 3 --engine-env BARO_TMAX=20480 --engine-env BARO_SPEC=0 > "$out/serve.log" 2>&1 & pid=$!
h=""; for _ in $(seq 600); do h=$(curl -sf "http://127.0.0.1:$port/health" 2>/dev/null || true); [[ $h == *'"ok"'* ]] && break
  kill -0 "$pid" 2>/dev/null || { echo "FAIL start: server died"; tail -20 "$out/serve.log"; exit 1; }; sleep 0.5; done
[[ $h == *'"ok"'* ]] || { echo "FAIL start: no /health in 300 s"; exit 1; }
{ echo "date=$(date -Is) head=$(git rev-parse --short HEAD) engine=$engine sha=$(sha256sum "$engine" | cut -c1-16) server_sha=$(sha256sum "$server" | cut -c1-16)"; echo "S=$S K=$K SCALE=$SCALE NDEV=$NDEV NTEST=$NTEST health=$(jq -c .limits <<<"$h")"; } > "$out/arm.txt"
group=0
req() {  # file question extra-json
  curl -sf --max-time 3600 "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":$2}],\"max_tokens\":$maxtok,\"chat_template_kwargs\":{\"enable_thinking\":false}$3}" > "$1.json" || echo '{}' > "$1.json"
  jq -r '.choices[0].message.content // "ERROR"' "$1.json" > "$1.txt"
}
run_arm() {  # name items-file k extra-fn (members run together, one group per item, 8 rows)
  local name=$1 f=$2 k=$3 fn=$4 d="$out/$1"; mkdir -p "$d"; cut -f1,2 "$f" > "$d/gold.tsv"; local par=$((8 / k)) inflight=0 rq=() idx gold q j
  while IFS=$'\t' read -r idx gold q; do
    group=$((group + 1))
    for j in $(seq 0 $((k - 1))); do req "$d/$idx.$j" "$q" "$($fn "$j" "$group")" & rq+=($!); done
    inflight=$((inflight + 1)); if [ "$inflight" -ge "$par" ]; then wait "${rq[@]}"; rq=(); inflight=0; fi
  done < "$f"
  [ ${#rq[@]} -gt 0 ] && wait "${rq[@]}"
  true
}
items 1 "$NDEV" > "$out/dev.tsv"; items $((NDEV + 1)) $((NDEV + NTEST)) > "$out/test.tsv"
seed_arm() { echo ",\"temperature\":0.7,\"fuse_group\":$2,\"fuse_k\":1,\"fuse_mode\":4,\"psv_scale\":$SCALE,\"psv_seed\":$SEED"; }
printf 'seed\tn\tcorrect\tacc\n' > "$out/dev-table.tsv"
for SEED in $(seq 1 "$S"); do
  run_arm "dev-seed-$SEED" "$out/dev.tsv" 1 seed_arm
  printf '%s\t%s\n' "$SEED" "$("$score" "$out/dev-seed-$SEED" gsm8k 1 0)" >> "$out/dev-table.tsv"
done
tail -n +2 "$out/dev-table.tsv" | sort -t$'\t' -k4,4gr -k1,1n | head -n "$K" | cut -f1 > "$out/chosen-seeds.txt"
echo "chosen seeds on dev: $(tr '\n' ' ' < "$out/chosen-seeds.txt")" | tee -a "$out/arm.txt"
mapfile -t CH < "$out/chosen-seeds.txt"
psv_arm() { echo ",\"temperature\":0.7,\"fuse_group\":$2,\"fuse_k\":$K,\"fuse_mode\":4,\"psv_scale\":$SCALE,\"psv_seed\":${CH[$1]}"; }
plain_arm() { echo ",\"temperature\":0.7,\"seed\":$((1000 + $1))"; }
single_arm() { echo ",\"temperature\":0"; }
run_arm psv-vote "$out/test.tsv" "$K" psv_arm
run_arm plain-vote "$out/test.tsv" "$K" plain_arm
run_arm single "$out/test.tsv" 1 single_arm
printf 'arm\tn\tcorrect\tacc\n' > "$out/table.tsv"
printf 'psv-vote\t%s\n' "$("$score" "$out/psv-vote" gsm8k 1 0)" >> "$out/table.tsv"
printf 'plain-vote\t%s\n' "$("$score" "$out/plain-vote" gsm8k "$K" 1)" >> "$out/table.tsv"
printf 'single\t%s\n' "$("$score" "$out/single" gsm8k 1 0)" >> "$out/table.tsv"
column -t "$out/table.tsv"
echo "PASS psv-select: $((S)) seeds scored on $NDEV dev items, 3 arms on $NTEST held-out items (no bar, see table)"
