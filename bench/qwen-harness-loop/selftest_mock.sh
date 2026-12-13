#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PORT="${MOCK_PORT:-18092}"
TMPD="$(mktemp -d /tmp/qwen-selftest-XXXXXX)"
TMP_CASES="$TMPD/cases.jsonl"
TMP_REQUESTS="$TMPD/requests.jsonl"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$TMPD"
}
trap cleanup EXIT

cat >"$TMP_CASES" <<'EOF'
{"id":"mock-1","prompt":"Classify the mock case from the system rules and answer in the requested format.","expect_claim":"true","expect_contains":["mock_ok"]}
EOF

python3 -u - "$PORT" "$TMP_REQUESTS" <<'PY' &
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[1])
requests_path = sys.argv[2]
PACK = "/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf"
WARM = "/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm"

class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({
                "ok": True, "status": "ok", "tokenizer": True, "engine_state": "idle",
                "pack": PACK,
                "limits": {"tmax": 16384, "spec_k": 2, "prefill": 0, "loop": 1,
                           "loop_depth": 1, "warm": WARM, "kv_quant": "f32"},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln)
        with open(requests_path, "a") as f:
            f.write(raw.decode().replace("\n", " ") + "\n")
        if self.path == "/v1/chat/completions":
            if b"Consolidated lessons" in raw:
                msg = "CLAIM: true\nEVIDENCE: mock_ok\nFIX: none\nCHECK: pytest\nVERDICT: pass"
            else:
                msg = "CLAIM: false\nEVIDENCE: other\nFIX: none\nCHECK: other\nVERDICT: fail"
            body = json.dumps({"choices": [{"message": {"content": msg}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
SERVER_PID=$!

export QWEN_URL="http://127.0.0.1:${PORT}/v1/chat/completions"
export QWEN_HEALTH="http://127.0.0.1:${PORT}/health"
export QWEN_CASES="$TMP_CASES"
export QWEN_LESSONS="$TMPD/lessons.md"
export QWEN_ROUNDS="$TMPD/rounds"
export QWEN_BRAIN_NOTE="$TMPD/no-brain-note.md"
export QWEN_SINDEX="$TMPD/no-sindex.md"
export EVAL_N=1

python3 "$ROOT/eval_mined.py"
python3 "$ROOT/runner.py"

python3 - "$TMP_REQUESTS" "$QWEN_LESSONS" <<'PY'
import json, pathlib, sys
reqs = [json.loads(l) for l in pathlib.Path(sys.argv[1]).read_text().splitlines() if l.strip()]
assert len(reqs) >= 3, f"expected eval + 2 runner requests, got {len(reqs)}"
def text_of(req):
    parts = []
    for m in req.get("messages", []):
        parts.append(str(m.get("content", "")))
    return "\n".join(parts) + json.dumps(req)
round2 = text_of(reqs[2])
for leak in ("mock_ok", "must output CLAIM", "missing CLAIM: true", "include evidence containing"):
    assert leak not in round2, f"round-2 prompt leaks {leak!r}"
lessons = pathlib.Path(sys.argv[2]).read_text()
assert "claim_mismatch" in lessons, lessons
for leak in ("mock_ok", "must output CLAIM"):
    assert leak not in lessons, f"lesson leaks {leak!r}"
print("LEAKCHECK PASS round2 prompt and lessons carry failure class only")
PY
echo "SELFTEST_MOCK PASS"
