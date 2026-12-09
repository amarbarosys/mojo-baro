#!/usr/bin/env bash
set -euo pipefail
# Smoke-probe an already-running baro-serve at prompt sizes.
# CPU-only client: does NOT start a server or invoke gpu-wait.
# Usage: QWEN_URL=... PROBE_K="1 4 16 32 64 128 200 256" STREAM=1 TIMEOUT_S=10800 MAX_TOKENS=16 ./ctx256k-smoke.sh

URL="${QWEN_URL:-http://127.0.0.1:8092/v1/chat/completions}"
HEALTH="${QWEN_HEALTH:-http://127.0.0.1:8092/health}"
MAX_TOKENS="${MAX_TOKENS:-16}"
TIMEOUT_S="${TIMEOUT_S:-120}"
STREAM="${STREAM:-1}"
PROBE_K="${PROBE_K:-1 4 16}"

health_json="$(curl -sf --max-time 5 "$HEALTH")" || {
  echo "FAIL: health check failed at $HEALTH" >&2
  exit 1
}
echo "health: $health_json"

probe_k() {
  local target_k="$1"
  local n_words=$(( target_k * 1024 ))
  local payload_file="/tmp/ctx256k_probe_${target_k}k.json"
  local out_file="/tmp/ctx256k_probe_${target_k}k.out"

  python3 - "$n_words" "$MAX_TOKENS" "$payload_file" "$STREAM" <<'PY'
import json, sys
n_words = int(sys.argv[1])
max_tokens = int(sys.argv[2])
out = sys.argv[3]
stream = sys.argv[4] == "1"
prompt = ("hello " * n_words) + "\nReply with OK."
req = {
    "model": "qwen4",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "temperature": 0.0,
    "stream": stream,
    "chat_template_kwargs": {"enable_thinking": False},
}
with open(out, "w") as f:
    json.dump(req, f)
PY

  local t0 t1 dt
  t0="$(date +%s.%N)"
  if [ "$STREAM" = "1" ]; then
    curl -sfN --max-time "$TIMEOUT_S" -X POST "$URL" -H "Content-Type: application/json" -d @"$payload_file" -o "$out_file" || {
      echo "FAIL: ${target_k}k request failed (stream)" >&2
      rm -f "$payload_file" "$out_file"
      exit 1
    }
  else
    curl -sf --max-time "$TIMEOUT_S" -X POST "$URL" -H "Content-Type: application/json" -d @"$payload_file" -o "$out_file" || {
      echo "FAIL: ${target_k}k request failed" >&2
      rm -f "$payload_file" "$out_file"
      exit 1
    }
  fi
  t1="$(date +%s.%N)"
  rm -f "$payload_file"

  python3 - "$target_k" "$t0" "$t1" "$out_file" "$STREAM" <<'PY'
import json, sys
k, t0, t1, path, stream = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5] == "1"
dt = max(t1 - t0, 1e-6)
raw = open(path).read()
pt = ct = 0
text = ""
if stream:
    # SSE: lines like data: {...} and data: [DONE]
    for line in raw.splitlines():
        if not line.startswith("data:"): continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]": continue
        try:
            d = json.loads(payload)
        except Exception:
            continue
        u = d.get("usage") or {}
        pt = u.get("prompt_tokens", pt) or pt
        ct = u.get("completion_tokens", ct) or ct
        ch = (d.get("choices") or [{}])[0]
        delta = (ch.get("delta") or {}).get("content") or ""
        if delta: text += delta
else:
    d = json.loads(raw)
    u = d.get("usage", {})
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    text = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
tps = ct / dt if ct else 0.0
ptps = pt / dt if pt else 0.0
print(f"probe={k}k prompt_tok={pt} comp_tok={ct} dt={dt:.3f}s prefill_tok_s={ptps:.1f} gen_tok_s={tps:.1f} stream={int(stream)} tail={text.strip()[-40:]!r}")
PY
  rm -f "$out_file"
}

for k in $PROBE_K; do
  probe_k "$k"
done
echo "PASS ctx256k-smoke"
