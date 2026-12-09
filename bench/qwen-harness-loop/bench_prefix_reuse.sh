#!/usr/bin/env bash
set -euo pipefail
# CPU-only client benchmark for P3 prefix/KV reuse.
# Requires an already-running baro-serve. Does NOT start server or gpu-wait.
# Usage:
#   URL=http://127.0.0.1:8092/v1/chat/completions PROMPT_TOKENS=32000 TURNS=3 MAX_TOKENS=16 \
#   STATE_MODE=mem ./bench/qwen-harness-loop/bench_prefix_reuse.sh
# STATE_MODE: none|mem|file (file uses STATE_FILE path)

URL="${URL:-http://127.0.0.1:8092/v1/chat/completions}"
HEALTH="${HEALTH:-http://127.0.0.1:8092/health}"
PROMPT_TOKENS="${PROMPT_TOKENS:-32000}"
TURNS="${TURNS:-3}"
MAX_TOKENS="${MAX_TOKENS:-16}"
TIMEOUT_S="${TIMEOUT_S:-3600}"
STATE_MODE="${STATE_MODE:-none}"
STATE_FILE="${STATE_FILE:-/tmp/q4x-prefix.state}"

curl -sf --max-time 5 "$HEALTH" >/tmp/prefix_reuse_health.json || { echo "FAIL: health $HEALTH" >&2; exit 1; }
echo "health=$(cat /tmp/prefix_reuse_health.json)"

python3 - "$URL" "$PROMPT_TOKENS" "$TURNS" "$MAX_TOKENS" "$TIMEOUT_S" "$STATE_MODE" "$STATE_FILE" <<'PY'
import json,sys,time,urllib.request
url=sys.argv[1]; n=int(sys.argv[2]); turns=int(sys.argv[3]); max_tokens=int(sys.argv[4]); timeout=int(sys.argv[5])
state_mode=sys.argv[6]; state_file=sys.argv[7]
# Build a stable long prefix once.
prefix=("hello " * n) + "\n"
def post(payload):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    t0=time.time()
    with urllib.request.urlopen(req,timeout=timeout) as r:
        d=json.loads(r.read())
    dt=time.time()-t0
    u=d.get('usage',{})
    txt=((d.get('choices') or [{}])[0].get('message') or {}).get('content','')
    return dt,u,txt

# Turn 1: establishes prefix. Turns 2..N: same prefix, different suffix.
def wait_idle():
    for _ in range(60):
        try:
            with urllib.request.urlopen(sys.argv[1].replace("/v1/chat/completions", "/health"), timeout=5) as r:
                if json.loads(r.read()).get("engine_state") == "idle":
                    return
        except Exception:
            pass
        time.sleep(0.5)

for i in range(1,turns+1):
    if i > 1:
        wait_idle()
    prompt = prefix + f"Turn {i}: reply with OK-{i}."
    payload={"model":"qwen4","messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0.0,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}
    if state_mode == 'mem':
        if i == 1:
            payload["state_save"] = "__mem__"
        else:
            payload["state_load"] = "__mem__"
            payload["state_prefix"] = True
    elif state_mode == 'file':
        if i == 1:
            payload["state_save"] = state_file
        else:
            payload["state_load"] = state_file
            payload["state_prefix"] = True
    dt,u,txt=post(payload)
    pt=u.get('prompt_tokens',0); ct=u.get('completion_tokens',0)
    print(f"turn={i} prompt_tok={pt} comp_tok={ct} dt={dt:.3f}s prefill_tok_s={(pt/dt if dt else 0):.1f} tail={txt.strip()[-30:]!r}")
print("PASS bench_prefix_reuse")
PY
