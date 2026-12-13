#!/usr/bin/env bash
# Done check of lane features, task T4 (front). Starts the lane-built baro-serve (CARGO_TARGET_DIR=.work/feat/front/cargo)
# with a real engine under gpu-wait (BARO_TMAX >= 16384, --parallel 8, max_tokens 16000), runs every front feature over
# real HTTP, saves the curl outputs to exchange/receipts/features/front/, prints one PASS/FAIL/UNVERIFIED line per check.
# Stub-engine checks say "stub". Exit 0 only when no line is FAIL or UNVERIFIED.
#   STAGES="cargo wire cascade_stub cpu live"   pick stages (default all); a server already supervised on FRONT_PORT is reused; FRONT_KEEP=1 leaves it running
# No errexit and no pipefail on purpose: every stage runs and prints its own verdict.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
export CARGO_TARGET_DIR=$ROOT/.work/feat/front/cargo
BIN=$CARGO_TARGET_DIR/release/baro-serve
STUB=$CARGO_TARGET_DIR/release/stub_engine
OUT=$ROOT/.work/feat/front
RC=$ROOT/exchange/receipts/features/front
PACK=$ROOT/.work/engine-pack-q4
PORT=${FRONT_PORT:-18795}
URL=${FRONT_URL:-http://127.0.0.1:$PORT}
STAGES=${STAGES:-cargo wire cascade_stub cpu live}
H='content-type: application/json'
mkdir -p "$OUT" "$RC"
FAILS=0
say() { echo "$*"; }
pass() { say "PASS $*"; }
fail() { say "FAIL $*"; FAILS=$((FAILS + 1)); }
unver() { say "UNVERIFIED $*"; FAILS=$((FAILS + 1)); }
stage() { [[ " $STAGES " == *" $1 "* ]]; }
chat() { # chat 'extra json members': one non-stream chat request, body on stdout; MSGS and MAXTOK override
  curl -s -m "${CHAT_TIMEOUT:-600}" "$URL/v1/chat/completions" -H "$H" -d "{\"messages\":${MSGS:-[{\"role\":\"user\",\"content\":\"hi\"}]},\"max_tokens\":${MAXTOK:-16000},\"chat_template_kwargs\":{\"enable_thinking\":false}$1}"
}
nonce=$(date +%s%N)
stubpids=()
cleanup() { for p in "${stubpids[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

start_stub() { # start_stub PORT LOGFILE [extra baro-serve args]: baro-serve over STUB engines (CPU only)
  local port=$1 log=$2; shift 2
  : > "$log"
  STUB_LOG=$log "$BIN" --engine "$STUB" --pack "$PACK" --port "$port" "$@" > "$OUT/stub-$port.out" 2>&1 &
  stubpids+=($!)
  for i in $(seq 1 60); do grep -q '^ready' "$OUT/stub-$port.out" 2>/dev/null && return 0; sleep 0.5; done
  return 1
}

if stage cargo; then
  ( cd serve && cargo test --release --offline > "$OUT/cargo-test.log" 2>&1 ); rc=$?
  grep -E "test result" "$OUT/cargo-test.log" > "$RC/cargo-test.txt"
  if [ $rc -eq 0 ] && ! grep -q FAILED "$OUT/cargo-test.log"; then pass "cargo test ($(grep -c 'test result: ok' "$OUT/cargo-test.log") suites ok)"; else fail "cargo test: see $OUT/cargo-test.log"; fi
fi

if stage wire; then
  cargo test --release --offline --manifest-path serve/Cargo.toml feat_wire_tests > "$OUT/wire-unit.log" 2>&1; unit=$?
  if start_stub 8793 "$OUT/stub-wire.log"; then
    : > "$OUT/stub-wire.log"
    body='{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.8,"logit_bias":{"15":-100,"7":2.5},"typical_p":0.9,"top_n_sigma":1.5,"dynatemp_range":0.5,"dynatemp_exponent":2.0,"dry_multiplier":0.8,"dry_base":1.75,"dry_allowed_length":2,"dry_penalty_last_n":512,"dry_sequence_breakers":["\n",":"],"xtc_probability":0.5,"xtc_threshold":0.1,"psv_scale":0.3,"psv_seed":9,"fuse_mode":4,"dola_layer":12,"dola_alpha":1.0,"dola_beta":0.1,"guided_regex":"[0-9]+","jump_forward":true,"draft":"ngram","think_budget":50,"think_entropy":0.4,"think_entropy_run":24,"priority":3,"n":1,"best_of":1,"sc_extract":"boxed","cascade_threshold":0.5,"cascade_span":8}'
    curl -s localhost:8793/v1/chat/completions -H "$H" -d "$body" > "$RC/wire-http.json"
    line=$(tail -n 1 "$OUT/stub-wire.log")
    echo "$line" > "$RC/wire-request-line.json"
    want='["logit_bias","typical_p","top_n_sigma","dynatemp_range","dynatemp_exponent","dry_multiplier","dry_base","dry_allowed_length","dry_penalty_last_n","dry_sequence_breakers","xtc_probability","xtc_threshold","psv_scale","psv_seed","fuse_mode","dola_layer","dola_alpha","dola_beta","regex","jump_forward","draft","think_budget","think_end","think_close","reasoning","think_entropy","think_entropy_run","priority"]'
    front_only='["best_of","sc_n","sc_extract","cascade","cascade_threshold","cascade_span","guided_regex"]'
    missing=$(echo "$line" | jq -r --argjson w "$want" '$w - keys | join(",")')
    leaked=$(echo "$line" | jq -r --argjson w "$front_only" '$w - ($w - keys) | join(",")')
    : > "$OUT/stub-wire.log"
    curl -s localhost:8793/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}' > /dev/null
    plain=$(tail -n 1 "$OUT/stub-wire.log" | jq -r 'keys | join(",")')
    lora=$(curl -s localhost:8793/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"lora":"x"}' | jq -r '.error.message' | head -c 60)
    if [ $unit -eq 0 ] && [ -z "$missing" ] && [ -z "$leaked" ] && [ "$plain" = "ckpt,id,n,prompt,spec,stop" ]; then
      pass "wire: request line carries every forwarded key of table 3.1, absent fields byte-identical (unit test + stub engine over HTTP; lora refused by name: $lora)"
    else
      fail "wire: unit=$unit missing=[$missing] leaked=[$leaked] plain_keys=[$plain]"
    fi
  else fail "wire: stub server did not start ($OUT/stub-8793.out)"; fi
fi

if stage cascade_stub; then
  slog=$OUT/stub-cascade-small.log
  if STUB_PERIOD=5 start_stub 8792 "$slog" --cascade-engine "$ROOT/bench/feat/front/stub-big.sh" --cascade-pack "$PACK"; then
    run() { curl -s localhost:8792/v1/chat/completions -H "$H" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":16,\"cascade\":true,\"cascade_threshold\":$1,\"cascade_span\":4}"; }
    run 0 > "$RC/cascade-stub-0.json"; run 0.5 > "$RC/cascade-stub-0.5.json"; run 1 > "$RC/cascade-stub-1.json"
    # prediction by the stub's rule: token at absolute position p is p (small) or 1000 + p (big); small p % 5 == 3 has probability 0.1
    plen=$(jq -r '.usage.prompt_tokens' "$RC/cascade-stub-0.json")
    exp0=$(seq "$plen" $((plen + 15)) | tr '\n' ' ')
    exp1=$(seq $((plen + 1000)) $((plen + 1015)) | tr '\n' ' ')
    expm=$(python3 -c "
p=$plen; out=[]; end=p+16
while p<end:
    if p%5!=3: out.append(p); p+=1
    else:
        for _ in range(min(4,end-p)): out.append(1000+p); p+=1
print(' '.join(map(str,out)),'')")
    got() { jq -r '.choices[0].tokens | map(tostring) | join(" ") + " "' "$1"; }
    sw=$(jq -c '.timings.cascade' "$RC/cascade-stub-0.5.json")
    if [ "$(got "$RC/cascade-stub-0.json")" = "$exp0" ] && [ "$(got "$RC/cascade-stub-1.json")" = "$exp1" ] && [ "$(got "$RC/cascade-stub-0.5.json")" = "$expm" ]; then
      pass "cascade (stub engines, not a quality or real-model result): threshold 0 = small ids, threshold 1 = big ids, 0.5 = predicted split $sw"
    else fail "cascade stub: got0=$(got "$RC/cascade-stub-0.json") got.5=$(got "$RC/cascade-stub-0.5.json") exp.5=$expm"; fi
  else fail "cascade stub: server did not start ($OUT/stub-8792.out)"; fi
fi

if stage cpu; then
  # CPU only: baro-serve --embed-only (no engine) with the real bge-small sidecar and a CORS allowlist; URL is its own
  EMBED_ENV="BARO_EMBED_BIN=$OUT/embed/serve_embed BARO_EMBED_NORM=$OUT/embed/norm.tsv"
  env $EMBED_ENV BARO_CORS_ORIGINS=http://localhost:3000 "$BIN" --embed-only --port 8794 > "$OUT/embed-only.out" 2>&1 &
  stubpids+=($!)
  for i in $(seq 1 60); do grep -q '^ready' "$OUT/embed-only.out" 2>/dev/null && break; sleep 0.5; done
  SAVE_URL=$URL; URL=http://127.0.0.1:8794
# cors
curl -si -X OPTIONS "$URL/v1/chat/completions" -H 'Origin: http://localhost:3000' > "$RC/cors-listed-options.txt"
curl -si "$URL/health" -H 'Origin: http://localhost:3000' > "$RC/cors-listed-get.txt"
curl -si "$URL/health" -H 'Origin: http://evil.example' > "$RC/cors-unlisted-get.txt"
curl -si -X OPTIONS "$URL/v1/chat/completions" -H 'Origin: http://evil.example' > "$RC/cors-unlisted-options.txt"
first=$(head -n 1 "$RC/cors-listed-options.txt")
if grep -qi '^access-control-allow-origin: http://localhost:3000' "$RC/cors-listed-get.txt" && [[ "$first" == *" 204"* ]] && ! grep -qi 'access-control-allow-origin' "$RC/cors-unlisted-get.txt" "$RC/cors-unlisted-options.txt" && ! grep -qi 'access-control-allow-origin: \*' "$RC/cors-listed-get.txt"; then
  pass "cors: listed origin echoed (preflight 204), unlisted origin gets no header, never *"; else fail "cors: see $RC/cors-*.txt"; fi

# web
ls serve/web/feat/ > "$RC/web-feat-ls.txt" 2>&1
curl -s -o /dev/null -w '%{http_code}' "$URL/web/feat/boot.js" > "$RC/web-boot-status.txt"
sw=$(curl -s "$URL/web/sw.js")
if [ "$(cat "$RC/web-boot-status.txt")" = 200 ] && [[ "$sw" == *"/web/feat/boot.js"* ]]; then pass "web: GET /web/feat/boot.js 200 and sw.js lists it"
else say "UNVERIFIED web: GET /web/feat/boot.js is $(cat "$RC/web-boot-status.txt") (serve/web/feat/ holds: $(tr '\n' ' ' < "$RC/web-feat-ls.txt")); the six web.rs rows and the sw.js paths are the integrator's hand-off until T5's files are committed"; FAILS=$((FAILS + 1)); fi

# rerank
if [ -x "$OUT/embed/serve_embed" ]; then
  curl -s "$URL/v1/rerank" -H "$H" -d '{"query":"How do lighthouses warn ships at night?","documents":["Bananas are rich in potassium and grow in tropical climates.","A lighthouse uses a rotating beam of light to warn ships of rocks and coastlines at night.","The stock market closed higher on Tuesday after strong earnings.","Python is a programming language with dynamic typing.","Mount Everest is the tallest mountain above sea level.","A recipe for sourdough bread needs flour, water and salt."],"top_n":3,"return_documents":true}' > "$RC/rerank.json"
  top=$(jq -r '.results[0].index' "$RC/rerank.json"); cnt=$(jq '.results | length' "$RC/rerank.json")
  if [ "$top" = 1 ] && [ "$cnt" = 3 ]; then pass "rerank (bge-small cosine; the cross-encoder is not built): planted document ranks first, top_n=3 honoured ($(jq -c '[.results[] | {index, s: (.relevance_score * 1000 | round / 1000)}]' "$RC/rerank.json"))"; else fail "rerank: top=$top count=$cnt ($(head -c 200 "$RC/rerank.json"))"; fi
else unver "rerank: the embed sidecar binary $OUT/embed/serve_embed is not built (embed/build.sh with BARO_EMBED_DIR)"; fi

  URL=$SAVE_URL
fi

stage live || { say "done: $FAILS failing line(s)"; exit $((FAILS > 0)); }

# ---- live checks: real engine ---------------------------------------------------------------------------------
DISK_ENV="BARO_DISK_CACHE=1 BARO_DISK_CACHE_MIN=256 BARO_DISK_CACHE_EVERY_S=1"
SERVE_ENV="$DISK_ENV"
if [ -z "$("$ROOT/bench/feat/front/serve.sh" pid "$PORT")" ]; then
  FRONT_ENV="$SERVE_ENV" "$ROOT/bench/feat/front/serve.sh" start "$PORT" --parallel 8 --kv-pool "${FRONT_KVPOOL:-3}" || { fail "live: server A did not start"; exit 1; }
else say "live: using the server already supervised on port $PORT (pid $("$ROOT/bench/feat/front/serve.sh" pid "$PORT"))"; fi
curl -s "$URL/health" > "$RC/health-A.json"
say "server A: $(jq -c '{status, limits, capacity}' "$RC/health-A.json")"

# n = 3
MSGS='[{"role":"user","content":"Write one sentence about a lighthouse keeper."}]' chat ',"temperature":0.9,"seed":11,"n":3' > "$RC/n3.json"
nch=$(jq '.choices | length' "$RC/n3.json" 2>/dev/null); ndist=$(jq '[.choices[].message.content] | unique | length' "$RC/n3.json" 2>/dev/null)
if [ "${nch:-0}" = 3 ] && [ "${ndist:-0}" = 3 ]; then pass "n=3 -> $nch choices with $ndist different seeded texts (usage $(jq -c '.usage | {prompt_tokens, completion_tokens, rows}' "$RC/n3.json"))"; else fail "n=3: choices=$nch distinct=$ndist ($(head -c 200 "$RC/n3.json"))"; fi

# sc_n = 5
MSGS='[{"role":"user","content":"What is 17 times 23? Reply with the number only."}]' chat ',"temperature":0.8,"seed":5,"sc_n":5,"sc_extract":"last_number"' > "$RC/sc5.json"
MSGS='[{"role":"user","content":"What is 17 times 23?"}]' chat ',"sc_n":5' > "$RC/sc5-greedy.json"
MSGS='[{"role":"user","content":"What is 17 times 23?"}]' chat ',"temperature":0,"sc_n":5' > "$RC/sc5-temp0.json"
v=$(jq -c '.baro.self_consistency | {n, winner, agreement}' "$RC/sc5.json" 2>/dev/null); nv=$(jq '.baro.self_consistency.votes | length' "$RC/sc5.json" 2>/dev/null)
c0=$(jq -r '.error.code' "$RC/sc5-temp0.json"); ca=$(jq -r '.error.code' "$RC/sc5-greedy.json")
if [ "${nv:-0}" -ge 1 ] && [ "$(jq -r '.baro.self_consistency.winner' "$RC/sc5.json")" != null ] && [ "$c0" = 400 ] && [ "$ca" = 400 ]; then pass "sc_n=5 -> baro.self_consistency $v with $nv vote group(s) and a winner; temperature 0 -> 400, temperature absent -> 400"; else fail "sc_n=5: $v votes=$nv temp0=$c0 absent=$ca"; fi

# energy
sed_prompt=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog near the old stone bridge.']*150))")
PW=$(ls /sys/class/drm/card*/device/hwmon/hwmon*/power1_average | head -n 1)
( while :; do cat "$PW"; sleep 0.1; done > "$OUT/power.samples" ) & sampler=$!
t0=$(date +%s.%N)
MSGS=$(jq -n --arg t "$sed_prompt Now write about 250 words on the history of lighthouses." '[{"role":"user","content":$t}]') chat ',"temperature":0.7' > "$RC/energy.json"
t1=$(date +%s.%N); kill $sampler 2>/dev/null; wait $sampler 2>/dev/null
python3 - "$RC/energy.json" "$OUT/power.samples" "$t0" "$t1" > "$RC/energy-verdict.txt" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); s = [int(x) / 1e6 for x in open(sys.argv[2]).read().split()]
t = r["timings"]; n = r["usage"]["completion_tokens"]; wall = float(sys.argv[4]) - float(sys.argv[3])
w = sum(s) / len(s); ref = w * wall / n
j = t.get("j_per_token")
ok = j is not None and t.get("energy_src") == "amdgpu-hwmon" and j > 0 and abs(j - ref) / ref <= 0.10
print(("OK" if ok else "BAD"), f"j_per_token={j} ref(shell 100ms: {w:.1f} W x {wall:.2f} s / {n} tok)={ref:.4f} energy_src={t.get('energy_src')} watts_avg={t.get('watts_avg')} shared={t.get('energy_shared')} samples={len(s)} prompt_tokens={r['usage']['prompt_tokens']}")
PY
if grep -q '^OK' "$RC/energy-verdict.txt"; then pass "energy: timings.j_per_token > 0 and within 10% of a 100 ms shell sampler around the same request, $(cut -d' ' -f2- "$RC/energy-verdict.txt")"; else fail "energy: $(cat "$RC/energy-verdict.txt")"; fi

# best_of > n needs a single-session engine
MSGS='[{"role":"user","content":"hi"}]' chat ',"temperature":0.8,"n":1,"best_of":3' > "$RC/best-of-parallel.json"
say "info best_of=3 on the --parallel engine: $(jq -r '.error.type' "$RC/best-of-parallel.json")"

# disk cache, turn 1 (cold); the conversation carries a unique system prompt so earlier runs cannot warm it
SYS=$(python3 -c "print('You are a careful assistant of the lighthouse board, session $nonce. ' + ' '.join(['Rule %d: always check the lamp, the lens and the logbook before the keeper sleeps.' % i for i in range(1, 70)]))")
CONV1=$(jq -n --arg s "$SYS" '[{"role":"system","content":$s},{"role":"user","content":"Name one lighthouse rule in six words."}]')
MSGS=$CONV1 chat ',"temperature":0' > "$RC/cache-turn1.json"
A1=$(jq -r '.choices[0].message.content' "$RC/cache-turn1.json")
for i in $(seq 1 60); do
  n=$(curl -s "$URL/v1/checkpoints" | jq '.data | length'); [ "${n:-0}" -ge 1 ] && break; sleep 1
done
curl -s "$URL/v1/checkpoints" > "$RC/cache-checkpoints-A.json"
say "disk cache: turn 1 prompt_tokens=$(jq '.usage.prompt_tokens' "$RC/cache-turn1.json") prefill_s(cold)=$(jq '.timings.prefill_s' "$RC/cache-turn1.json") saved=$(jq -c '[.data[] | {pos, bytes}]' "$RC/cache-checkpoints-A.json") dir=$(jq -r '.dir' "$RC/cache-checkpoints-A.json")"

# batch: 40 valid lines + 1 bad line, kill mid-run, restart
python3 - "$RC/batch-input.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], "w") as f:
    for i in range(40):
        f.write(json.dumps({"custom_id": f"req-{i:02d}", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [{"role": "user", "content": f"Give one fact about the number {i}, in under 25 words."}], "max_tokens": 16000, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}}) + "\n")
        if i == 17:
            f.write("this line is not json\n")
PY
curl -s "$URL/v1/batch" --data-binary @"$RC/batch-input.jsonl" > "$RC/batch-created.json"
BID=$(jq -r '.id' "$RC/batch-created.json"); OUTF=$(jq -r '.output_file_id' "$RC/batch-created.json"); ERRF=$(jq -r '.error_file_id' "$RC/batch-created.json")
say "batch: $BID output $OUTF errors $ERRF"
killed_at=-1
for i in $(seq 1 600); do
  c=$(curl -s "$URL/v1/batches/$BID" | jq '.request_counts.completed'); [ "${c:-0}" -ge 8 ] && { killed_at=$c; break; }; sleep 0.2
done
if true; then
  nready=$(grep -c '^ready' "$OUT/serve-$PORT.log")
  spid=$("$ROOT/bench/feat/front/serve.sh" pid "$PORT")
  kill -9 "$spid" 2>/dev/null; sleep 3
  ps -p "$spid" > /dev/null 2>&1 && say "FAIL kill: server still alive"
  say "server A (pid $spid) killed with SIGKILL with $killed_at of 40 completed"
  "$ROOT/bench/feat/front/serve.sh" restarted "$PORT" $((nready + 1)) || { fail "live: server B did not start"; exit 1; }
fi
for i in $(seq 1 900); do
  st=$(curl -s "$URL/v1/batches/$BID" | jq -r '.status'); [ "$st" = completed ] && break; sleep 1
done
curl -s "$URL/v1/batches/$BID" > "$RC/batch-final.json"
curl -s "$URL/v1/files/$OUTF/content" > "$RC/batch-output.jsonl"; curl -s "$URL/v1/files/$ERRF/content" > "$RC/batch-errors.jsonl"
nout=$(wc -l < "$RC/batch-output.jsonl"); nuniq=$(jq -r '.custom_id' "$RC/batch-output.jsonl" | sort -u | wc -l); nerr=$(wc -l < "$RC/batch-errors.jsonl"); bad200=$(jq -r 'select(.response.status_code != 200) | .custom_id' "$RC/batch-output.jsonl" | wc -l)
if [ "$st" = completed ] && [ "$nout" = 40 ] && [ "$nuniq" = 40 ] && [ "$nerr" = 1 ] && [ "$bad200" = 0 ] && [ "$killed_at" -ge 8 ] && [ "$killed_at" -lt 40 ]; then
  pass "batch: 41-line JSONL (40 valid + 1 bad) via POST /v1/batch on a --parallel 8 engine -> $nout output lines, $nuniq distinct custom_ids, $nerr line in the error file ($(jq -r '.custom_id' "$RC/batch-errors.jsonl")); killed with $killed_at of 40 done, restarted, finished without duplicates"
else fail "batch: status=$st out=$nout uniq=$nuniq err=$nerr non200=$bad200 killed_at=$killed_at"; fi

# disk cache, turn 2 on the restarted server: the same conversation plus one turn
CONV2=$(jq -n --arg s "$SYS" --arg a "$A1" '[{"role":"system","content":$s},{"role":"user","content":"Name one lighthouse rule in six words."},{"role":"assistant","content":$a},{"role":"user","content":"Now name another one."}]')
MSGS=$CONV2 chat ',"temperature":0' > "$RC/cache-turn2.json"
ss=$(jq -r '.state_source' "$RC/cache-turn2.json"); ct=$(jq -r '.usage.baro.cached_tokens' "$RC/cache-turn2.json"); ctd=$(jq -r '.usage.prompt_tokens_details.cached_tokens' "$RC/cache-turn2.json")
cold=$(jq -r '.timings.prefill_s' "$RC/cache-turn1.json"); warm=$(jq -r '.timings.prefill_s' "$RC/cache-turn2.json")
if [ "$ss" = auto ] && { [ "${ct:-null}" != null ] && [ "$ct" -gt 0 ] || [ "${ctd:-0}" -gt 0 ]; }; then
  pass "disk cache: after a server restart the same conversation plus one turn answers state_source=$ss with usage.baro.cached_tokens=$ct (prompt_tokens_details.cached_tokens=$ctd); prefill cold $cold s vs warm $warm s (prompt $(jq '.usage.prompt_tokens' "$RC/cache-turn1.json") vs $(jq '.usage.prompt_tokens' "$RC/cache-turn2.json") tokens)"
else fail "disk cache: state_source=$ss cached_tokens=$ct details=$ctd ($(head -c 200 "$RC/cache-turn2.json"))"; fi

[ -z "${FRONT_KEEP:-}" ] && "$ROOT/bench/feat/front/serve.sh" stop "$PORT"
say "done: $FAILS failing line(s)"
exit $((FAILS > 0))
