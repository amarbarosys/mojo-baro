#!/usr/bin/env bash
# Lane features item 29: Forge-1 E2B through baro-serve with sampling. Real HTTP POST /v1/chat/completions to baro-serve
# running the lane-built gemma4 engine (serve/gemma4.mojo, softcap + amar_sample_row at temperature > 0).
#   A  temperature 0 twice: the same non-empty text; the engine's request line and token lines are captured by a tee
#      wrapper, and the K ids of the first request equal the one-shot BARO_GEN=K path on the same prompt ids
#   B  temperature 0.8 top_p 0.95: seed 11 twice gives the same text, seed 12 a different one
#   C  engine level, one request line per refused key (design table 3.2): an error line that names the key, 23 of 23
# max_tokens 16000 on every HTTP request (the answer ends at EOS); window 16384.
# Usage: bench/gemma4-serve.sh ENGINE PACK OUTDIR   (queues itself under gpu-wait)
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE=$(realpath "$1"); PACK=$(realpath "$2"); OUT=$(realpath -m "$3"); PORT=${PORT:-8097}
SERVE=${SERVE:-serve/target/release/baro-serve}
. bench/min16k.sh; min16k 16384 16000
if [ -z "${G4_INJOB:-}" ]; then
  [ -x "$ENGINE" ] && [ -x "$SERVE" ] || { echo "FAIL setup: engine or baro-serve missing"; exit 1; }
  mkdir -p "$OUT"
  exec gpu-wait run --timeout 900 --vram 14 --mem 16 --cwd "$PWD" -- env G4_INJOB=1 PORT="$PORT" SERVE="$SERVE" "$PWD/$0" "$ENGINE" "$PACK" "$OUT"
fi
mkdir -p "$OUT/tee"
cat > "$OUT/engine-tee.sh" <<'EOF'
#!/usr/bin/env bash
tee "$G4_TEE/in.jsonl" | "$G4_ENGINE" | tee "$G4_TEE/out.jsonl"
EOF
chmod +x "$OUT/engine-tee.sh"
: > "$OUT/tee/in.jsonl"; : > "$OUT/tee/out.jsonl"
setsid "$SERVE" --engine "$OUT/engine-tee.sh" --pack "$PACK" --port "$PORT" \
  --engine-env MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=60 --engine-env G4_TEE="$OUT/tee" --engine-env G4_ENGINE="$ENGINE" \
  > "$OUT/serve.log" 2>&1 &
SPID=$!
trap 'kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null' EXIT
up=0
for _ in $(seq 1 240); do
  h=$(curl -sf "http://127.0.0.1:$PORT/health" || true)
  if [[ "$h" == *ok* || "$h" == *ready* ]]; then up=1; break; fi
  kill -0 "$SPID" 2>/dev/null || { echo "FAIL serve: exited, $(tail -3 "$OUT/serve.log")"; exit 1; }
  sleep 1
done
[ "$up" = 1 ] || { echo "FAIL serve: no health in 240 s"; exit 1; }
echo "health $h" | tee "$OUT/health.json"
chat() {  # label temperature seed -> text in OUT/label.txt, raw reply in OUT/label.json
  local body
  body=$(jq -nc --argjson t "$2" --argjson s "$3" '{model:"gemma4",messages:[{role:"user",content:"What is your name? Then: 17*23=?"}],max_tokens:16000,temperature:$t,top_p:0.95,seed:$s,stream:false}')
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$OUT/$1.json"
  jq -r '.choices[0].message.content // empty' "$OUT/$1.json" > "$OUT/$1.txt"
  [ -s "$OUT/$1.txt" ] || { echo "FAIL chat $1: no text, $(head -c 300 "$OUT/$1.json")"; exit 1; }
}
rc=0
chat a1 0 1; chat a2 0 1
if cmp -s "$OUT/a1.txt" "$OUT/a2.txt"; then echo "PASS A1 temperature 0 twice: same text ($(wc -c < "$OUT/a1.txt") bytes): $(tr '\n' ' ' < "$OUT/a1.txt" | cut -c1-120)"; else echo "FAIL A1 temperature 0 text differs between two runs"; rc=1; fi
chat s11a 0.8 11; chat s11b 0.8 11; chat s12 0.8 12
if cmp -s "$OUT/s11a.txt" "$OUT/s11b.txt"; then echo "PASS B1 same seed twice: same text"; else echo "FAIL B1 seed 11 twice differs"; rc=1; fi
if cmp -s "$OUT/s11a.txt" "$OUT/s12.txt"; then echo "FAIL B2 seeds 11 and 12 gave the same text"; rc=1; else echo "PASS B2 seeds 11 and 12 differ"; fi
first=$(head -1 "$OUT/tee/in.jsonl")
rid=$(sed -n 's/^{"id":\([0-9]*\),.*/\1/p' <<< "$first")
sed -n 's/.*"prompt":\[\([0-9,]*\)\].*/\1/p' <<< "$first" | tr ',' '\n' > "$OUT/prompt.ids"
srv=$(sed -n "s/^{\"id\":$rid,\"tok\":\([-0-9]*\)}.*/\1/p" "$OUT/tee/out.jsonl" | tr '\n' ' ')
K=$(wc -w <<< "$srv")
[ "$K" -ge 1 ] || { echo "FAIL one-shot: no token lines for request $rid in the tee capture"; exit 1; }
env BARO_PACK="$PACK" BARO_PROMPT="$OUT/prompt.ids" BARO_GEN="$K" BARO_TMAX=16384 "$ENGINE" > "$OUT/oneshot.log" 2>&1 || { echo "FAIL one-shot engine exit, see $OUT/oneshot.log"; exit 1; }
one=$(sed -n 's/^generated: *//p' "$OUT/oneshot.log" | xargs)
if [ "$(xargs <<< "$srv")" = "$one" ]; then echo "PASS A2 temperature 0 over HTTP: $K ids equal the one-shot BARO_GEN path"; else echo "FAIL A2 ids differ: serve [${srv:0:80}] one-shot [${one:0:80}]"; rc=1; fi
keys="logit_bias typical_p top_n_sigma dynatemp_range dynatemp_exponent dry_multiplier dry_base dry_allowed_length dry_penalty_last_n dry_sequence_breakers xtc_probability xtc_threshold psv_scale psv_seed fuse_mode dola_layer dola_alpha dola_beta regex think_budget think_entropy think_entropy_run lora"
: > "$OUT/refuse.jsonl"; i=0
for k in $keys; do
  i=$((i + 1))
  case $k in
    logit_bias) v='[[5,1]]';; dry_sequence_breakers) v='["a"]';; regex) v='"a"';; lora) v='[["x",1]]';; *) v=1;;
  esac
  printf '{"id":%d,"prompt":[2,3],"n":2,"%s":%s}\n' "$i" "$k" "$v" >> "$OUT/refuse.jsonl"
done
env BARO_PACK="$PACK" BARO_SERVE=1 BARO_TMAX=16384 "$ENGINE" < "$OUT/refuse.jsonl" > "$OUT/refuse.out" 2>&1 || true
named=0; i=0
for k in $keys; do
  i=$((i + 1))
  line=$(grep "\"id\":$i," "$OUT/refuse.out" | head -1 || true)
  if [[ "$line" == *'"error"'* && "$line" == *"$k"* ]]; then named=$((named + 1)); else echo "FAIL C refusal of $k: [$line]"; fi
done
nk=$(wc -w <<< "$keys")
if [ "$named" = "$nk" ]; then echo "PASS C refusals: $named/$nk keys answered by name"; else echo "FAIL C refusals: $named/$nk"; rc=1; fi
if [ $rc = 0 ]; then echo "PASS gemma4-serve"; else echo "FAIL gemma4-serve"; fi
exit $rc
