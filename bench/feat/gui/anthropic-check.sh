#!/usr/bin/env bash
# Done check of lane features, task T5, item 14: a real POST /v1/messages sent twice to baro-front with a real engine.
# The second answer must carry cache_read_input_tokens > 0 and the number must equal the `cached` of the engine's own
# done line for that request (the engine's stdout is tee'd by a wrapper, so the engine is the witness, not the front).
# Run it inside one gpu-wait job (it starts the engine itself; gpu-wait drops the environment, so knobs are set here):
#   gpu-wait run --shared --vram 10 --mem 12 --timeout 1700 -- bench/feat/gui/anthropic-check.sh
# Needs .work/feat/gui/baro-front (mojo build serve/front/main.mojo -I . -I serve -I serve/front), the engine and a dense pack.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$PWD
OUT=$ROOT/.work/feat/gui
RC=$ROOT/exchange/receipts/features/gui
ENGINE=${ENGINE:-$ROOT/.work/engine}
PACK=${PACK:-$ROOT/.work/engine-pack-q4}
PORT=${PORT:-18433}
U=http://127.0.0.1:$PORT
mkdir -p "$OUT" "$RC"
[ -x "$OUT/baro-front" ] || { echo "FAIL setup: $OUT/baro-front is not built"; exit 1; }
LOG=$OUT/engine-done.log
: > "$LOG"
cat > "$OUT/engine-tee.sh" <<EOF
#!/usr/bin/env bash
exec "$ENGINE" "\$@" | tee -a "$LOG"
EOF
chmod +x "$OUT/engine-tee.sh"
export BARO_TMAX=16384
"$OUT/baro-front" "$OUT/engine-tee.sh" "$PACK" --host 127.0.0.1 --port "$PORT" > "$OUT/front.out" 2>&1 &
FRONT=$!
echo "$FRONT" > "$OUT/front.pid"
trap 'kill $FRONT 2>/dev/null || true; wait $FRONT 2>/dev/null || true' EXIT
for i in $(seq 1 600); do
  curl -sf -m 2 "$U/health" > /dev/null 2>&1 && break
  h=$(curl -s -m 2 "$U/health" 2>/dev/null || true)
  case "$h" in *engine_dead*) echo "FAIL start: the engine died (out of VRAM while other jobs held the card?), see $OUT/front.out"; exit 1;; esac
  kill -0 "$FRONT" 2>/dev/null || { echo "FAIL start: baro-front exited, see $OUT/front.out"; exit 1; }
  sleep 1
done
curl -sf -m 2 "$U/health" > /dev/null || { echo "FAIL start: no /health in 600 s"; exit 1; }
# a system block of roughly 2000 tokens, marked as the cache breakpoint
FILL=$(node -e 'let s="";for(let i=0;i<150;i++)s+="Rule "+i+": answer briefly, never invent a source, keep every reply under one line. ";process.stdout.write(s)')
BODY=$(node -e 'const f=process.argv[1];process.stdout.write(JSON.stringify({max_tokens:16000,system:[{type:"text",text:f,cache_control:{type:"ephemeral"}}],messages:[{role:"user",content:"Reply with the single word ok."}]}))' "$FILL")
for n in 1 2; do
  curl -s -m 900 "$U/v1/messages" -H 'content-type: application/json' -d "$BODY" > "$RC/messages-call$n.json"
  echo "call $n: $(node -e 'const j=JSON.parse(require("fs").readFileSync(process.argv[1]));console.log(JSON.stringify(j.usage||j))' "$RC/messages-call$n.json")"
done
sleep 1
grep -o '"cached":[0-9]*' "$LOG" > "$RC/engine-cached.txt" || true
node -e '
const fs = require("fs");
const [rc, n] = [process.argv[1], 2];
const u = (k) => JSON.parse(fs.readFileSync(rc + "/messages-call" + k + ".json")).usage;
const cached = fs.readFileSync(rc + "/engine-cached.txt", "utf8").trim().split("\n").filter(Boolean).map((l) => Number(l.split(":")[1]));
const [u1, u2] = [u(1), u(2)];
const fail = (m) => { console.log("FAIL " + m); process.exit(1); };
if (cached.length < 2) fail("engine done lines seen: " + cached.length + " (need 2), see engine-done.log");
if (!(u1.cache_creation_input_tokens > 0)) fail("call 1 cache_creation_input_tokens is " + u1.cache_creation_input_tokens);
if (!(u2.cache_read_input_tokens > 0)) fail("call 2 cache_read_input_tokens is " + u2.cache_read_input_tokens);
if (u2.cache_read_input_tokens !== cached[1]) fail("call 2 cache_read " + u2.cache_read_input_tokens + " != engine cached " + cached[1]);
if (u1.cache_read_input_tokens !== cached[0]) fail("call 1 cache_read " + u1.cache_read_input_tokens + " != engine cached " + cached[0]);
console.log("PASS anthropic cache: call1 creation=" + u1.cache_creation_input_tokens + " read=" + u1.cache_read_input_tokens + " | call2 read=" + u2.cache_read_input_tokens + " creation=" + u2.cache_creation_input_tokens + " input=" + u2.input_tokens + " | engine cached " + cached.join(","));
' "$RC"
