#!/usr/bin/env bash
# Omitted max_tokens must fill the window (4205a07), not be refused as
# over-context. Three requests on one resident engine at BARO_TMAX=16384:
# omitted -> 200 with prompt + completion <= TMAX; explicit 20000 -> still
# refused (the fit applies only to the default); explicit 16000 -> 200.
# GPU: minutes. Run through gpu-wait, never bare.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${1:-.work/maxtok-smoke}
engine=${BARO_ENGINE:-.work/engine}
pack=${BARO_PACK:-.work/engine-pack-q4}
serve=${BARO_SERVE_BIN:-serve/target/release/baro-serve}
export BARO_TMAX=${BARO_TMAX:-16384}
mkdir -p "$out"
exec > >(tee "$out/smoke.log") 2>&1

fail() { echo "FAIL $1: $2"; exit 1; }
[ "$BARO_TMAX" -ge 16384 ] || fail setup "BARO_TMAX $BARO_TMAX under the 16K floor"
[ -x "$serve" ] || fail setup "missing $serve"
[ -x "$engine" ] || fail setup "missing $engine"
[ -d "$pack" ] || fail setup "missing pack $pack"

echo "serve sha256=$(sha256sum "$serve" | cut -d' ' -f1) BARO_TMAX=$BARO_TMAX"
"$serve" --engine "$engine" --pack "$pack" --port 0 > "$out/server.stdout" 2> "$out/server.stderr" &
srv=$!
cleanup() { kill -INT "$srv" 2>/dev/null || true; wait "$srv" 2>/dev/null || true; }
trap cleanup EXIT

for _ in $(seq 1 600); do
  grep -q '^listening on' "$out/server.stdout" && break
  kill -0 "$srv" 2>/dev/null || fail start "server exited: $(tail -3 "$out/server.stderr")"
  sleep 0.5
done
url=$(grep -oE 'https?://[^ ]+' "$out/server.stdout" | head -1 || true)
[ -n "$url" ] || fail start "no listening URL"

curl -fsS "$url/health" > "$out/health.json" || fail health "GET /health failed"
tmax=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['limits']['tmax'])" "$out/health.json")
echo "read-back limits.tmax=$tmax"
[ "$tmax" = "$BARO_TMAX" ] || fail readback "engine tmax $tmax != BARO_TMAX $BARO_TMAX"

req() {
  curl -sS -o "$out/$1.json" -w '%{http_code}' -X POST "$url/v1/completions" \
    -H 'content-type: application/json' -d "$2"
}
# Token ids: the pack ships no tokenizer.json. No stop string, so the omitted
# request may run to the window (about 2 minutes at 16K).
p='"prompt": [785, 6722, 315, 9625, 374], "temperature": 0'

c=$(req omitted "{$p}")
echo "omitted: http $c $(head -c 300 "$out/omitted.json")"
[ "$c" = 200 ] || fail omitted "http $c"
python3 - "$out/omitted.json" "$tmax" <<'PY' || fail omitted "usage check"
import json, sys
r = json.load(open(sys.argv[1])); u = r["usage"]
assert u["prompt_tokens"] + u["completion_tokens"] <= int(sys.argv[2]), u
print("omitted usage", u, "finish", r["choices"][0].get("finish_reason"))
PY

c=$(req over "{$p, \"max_tokens\": 20000}")
echo "explicit 20000: http $c"
[ "$c" != 200 ] || fail over "explicit over-window max_tokens was accepted"

c=$(req explicit "{$p, \"max_tokens\": 16000}")
echo "explicit 16000: http $c"
[ "$c" = 200 ] || fail explicit "http $c"

echo "PASS maxtok-default-smoke"
