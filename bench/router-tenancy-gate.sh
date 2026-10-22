#!/usr/bin/env bash
# CPU-only gate for router tenancy: admin-guarded engine registration,
# engine/model pinning, client Authorization stripped, upstream key injected.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-.work/router-tenancy-gate}
router_bin=${ROUTER_BIN:-serve/target/release/router}
mkdir -p "$out"
[ -x "$router_bin" ] || { echo "FAIL setup: missing executable $router_bin"; exit 1; }
python3 - "$out" "$router_bin" <<'PY'
import http.server, json, pathlib, socket, subprocess, sys, threading, time, urllib.request, urllib.error, os

out = pathlib.Path(sys.argv[1])
seen = {}

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def engine(name):
    class Engine(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def reply(self, value):
            data = json.dumps(value).encode()
            self.send_response(200); self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path == "/v1/models":
                return self.reply({"data": [{"id": "mock-a"}]})
            self.send_response(404); self.end_headers()
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen[name] = {"auth": self.headers.get("authorization"), "model": body.get("model")}
            self.reply({"engine": name})
    port = free_port()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return port

def call(method, url, body=None, token=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None)
    req.add_header("content-type", "application/json")
    if token: req.add_header("authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"null")

p1, p2, rp = engine("one"), engine("two"), free_port()
log = open(out / "router.log", "w")
router = subprocess.Popen([sys.argv[2], "--port", str(rp)], stdout=log, stderr=log,
                          env={**os.environ, "BARO_ROUTER_ADMIN_TOKEN": "adm", "BARO_ROUTER_ENGINES": ""})
base = f"http://127.0.0.1:{rp}"
fails, lines = [], []
def check(name, ok, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())
    if not ok: fails.append(name)
try:
    for _ in range(50):
        try: urllib.request.urlopen(base + "/health", timeout=1); break
        except Exception: time.sleep(0.1)
    st, _ = call("POST", base + "/v1/engines", {"id": "u1-home", "url": f"http://127.0.0.1:{p1}", "key": "sk-up"})
    check("register-needs-admin", st == 401, f"status={st}")
    st, _ = call("POST", base + "/v1/engines", {"id": "u1-home", "url": f"http://127.0.0.1:{p1}", "key": "sk-up"}, "adm")
    check("register-u1", st == 200, f"status={st}")
    st, _ = call("POST", base + "/v1/engines", {"id": "u2-lan", "url": f"http://127.0.0.1:{p2}"}, "adm")
    check("register-u2", st == 200, f"status={st}")
    st, _ = call("POST", base + "/v1/engines", {"id": "bad/id", "url": f"http://127.0.0.1:{p2}"}, "adm")
    check("reject-slash-id", st == 400, f"status={st}")
    healthy = False
    for _ in range(80):
        info = call("GET", base + "/v1/node-info")[1]
        if sum(1 for e in info["engines"] if e["healthy"] and e["models"] == ["mock-a"]) == 2: healthy = True; break
        time.sleep(0.25)
    check("both-engines-adopted", healthy)
    for _ in range(3):
        st, body = call("POST", base + "/v1/chat/completions", {"model": "u1-home/mock-a", "messages": []}, "client-secret")
        check("pin-u1", st == 200 and body == {"engine": "one"}, f"{st} {body}")
        st, body = call("POST", base + "/v1/chat/completions", {"model": "u2-lan/mock-a", "messages": []}, "client-secret")
        check("pin-u2", st == 200 and body == {"engine": "two"}, f"{st} {body}")
    check("u1-upstream-key", seen.get("one", {}).get("auth") == "Bearer sk-up", str(seen.get("one")))
    check("u1-model-rewritten", seen.get("one", {}).get("model") == "mock-a", str(seen.get("one")))
    check("u2-client-auth-stripped", seen.get("two", {}).get("auth") is None, str(seen.get("two")))
    st, _ = call("DELETE", base + "/v1/engines/u1-home", token="adm")
    check("remove-u1", st == 200, f"status={st}")
    ids = [e["id"] for e in call("GET", base + "/v1/node-info")[1]["engines"]]
    check("u1-gone", ids == ["u2-lan"], str(ids))
finally:
    router.terminate(); router.wait(timeout=10)
(out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
if fails:
    print(f"FAIL {len(fails)}/{len(lines)} {' '.join(sorted(set(fails)))} log={out}/router.log"); sys.exit(1)
print(f"PASS router tenancy gate {len(lines)}/{len(lines)}")
PY
