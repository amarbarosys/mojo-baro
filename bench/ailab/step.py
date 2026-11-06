#!/usr/bin/env python3
"""P5/P6 oracle driver: N bodies per step through street-sim's own ask_openai, real HTTP to one server.

  bench/ailab/step.py URL N STEPS OUT [--states DIR] [--warm K] [--model NAME]

Each step starts N threads at once (lockstep, as ailab_run.py does); body b of step s takes state (s*N + b) % len(states)
from bench/ailab/states-tp (a fresh state per body per step), builds its prompt with the runner's own `ask`, and runs the
runner's `ask_openai` unmodified (street-sim imported read-only through capture.py). Two seams only: the game bridge is
capture.install_bridge (canned replies, no socket) and urllib.request.urlopen is wrapped so every POST (a) gets its
max_tokens raised to 16000 (repo floor; answers are 34 to 60 tokens, the cap does not bind) and (b) is recorded with its
HTTP status, seconds and usage. A non-200 the runner swallows (it re-asks WITHOUT tools on an HTTPError) still shows in
posts.tsv. Step wall = the slowest body's ask.
Files in OUT: posts.tsv (step body state round code secs prompt_tok completion_tok), asks.tsv (step body state rounds secs
err), steps.tsv (step wall_s asks posts errors), vram.tsv (step used_bytes), summary.txt (one line, also printed).
The first --warm steps run but are left out of the summary. Env STUB_VRAM replaces the sysfs VRAM read (CPU dry runs), STUB_VRAM_GROW adds that many bytes per step.
Exit 0 = ran every step; the verdict (errors, 429, p95) belongs to the caller (step.sh).
"""
import glob, io, json, os, sys, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capture as C  # noqa: E402  (also puts street-sim on sys.path, read only)

R = C.R
local = threading.local()
rec_lock = threading.Lock()
posts = []


def vram(step=0):
    if os.environ.get("STUB_VRAM"):  # STUB_VRAM_GROW: bytes added per step, the soak verdict's negative control
        return int(os.environ["STUB_VRAM"]) + step * int(os.environ.get("STUB_VRAM_GROW", "0"))
    v = [int(open(p).read()) for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")]
    return max(v) if v else -1


def note_post(code, secs, ptok, ctok):
    with rec_lock:
        posts.append((local.step, local.body, local.state, local.round, code, secs, ptok, ctok))
    local.round += 1


def shim(real):
    def urlopen(req, timeout=None):
        req.data = C.floor_body(req.data)
        t0 = time.time()
        try:
            raw = real(req, timeout=timeout).read()
        except urllib.error.HTTPError as e:
            note_post(e.code, round(time.time() - t0, 3), 0, 0)
            raise
        except Exception:
            note_post("EXC", round(time.time() - t0, 3), 0, 0)
            raise
        use = json.loads(raw).get("usage") or {}
        note_post(200, round(time.time() - t0, 3), use.get("prompt_tokens", 0), use.get("completion_tokens", 0))
        return io.BytesIO(raw)
    return urlopen


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else float("nan")


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        sys.exit(__doc__)
    url, n, steps, out = a[0].rstrip("/"), int(a[1]), int(a[2]), a[3]
    sd, warm, model = f"{HERE}/states-tp", 0, "local"
    i = 4
    while i < len(a):
        if a[i] == "--states":
            sd, i = a[i + 1], i + 2
        elif a[i] == "--warm":
            warm, i = int(a[i + 1]), i + 2
        elif a[i] == "--model":
            model, i = a[i + 1], i + 2
        else:
            sys.exit(f"FAIL args: unknown {a[i]}")
    items = C.load_states(sd)
    os.makedirs(out, exist_ok=True)
    ports = [7910 + b for b in range(n)]
    state_of = {}
    C.install_bridge(state_of)
    urllib.request.urlopen = shim(urllib.request.urlopen)
    homes = f"{C.REPO}/.work/ailab/step-home"
    asks, stepfile, vfile = [], open(f"{out}/steps.tsv", "w"), open(f"{out}/vram.tsv", "w")
    for s in range(steps):
        res = [None] * n

        def body(b):
            item = items[(s * n + b) % len(items)]
            sid, name, back, st, diary = item
            k = int(sid[1:])
            state = C.runner_state(k, st, diary)
            h = f"{homes}/b{b}"
            C.fake_home(h, diary, [diary[0]] if k % 2 else [])
            state_of[ports[b]] = state
            local.step, local.body, local.state, local.round = s, b, sid, 1
            t0, err = time.time(), ""
            try:
                R.ask({"name": name, "backend": "openai", "url": url, "model": model, "backstory": back}, h, ports[b], state, False)
            except Exception as e:  # the runner logs a failed ask and idles the body
                err = f"{type(e).__name__}: {e}"[:120].replace("\t", " ").replace("\n", " ")
            res[b] = (s, b, sid, local.round - 1, round(time.time() - t0, 3), err)
        ts = [threading.Thread(target=body, args=(b,)) for b in range(n)]
        t0 = time.time()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = round(time.time() - t0, 3)
        asks += res
        errs = sum(1 for r in res if r[5])
        stepfile.write(f"{s}\t{wall}\t{len(res)}\t{sum(r[3] for r in res)}\t{errs}\t{int(s < warm)}\n")
        stepfile.flush()
        vfile.write(f"{s}\t{vram(s)}\n")
        vfile.flush()
        print(f"step {s}: wall {wall} s, {n} asks, {errs} errors", flush=True)
    with open(f"{out}/posts.tsv", "w") as f:
        for p in posts:
            f.write("\t".join(str(x) for x in p) + "\n")
    with open(f"{out}/asks.tsv", "w") as f:
        for r in asks:
            f.write("\t".join(str(x) for x in r) + "\n")
    keep = [r for r in asks if r[0] >= warm]
    walls = [float(l.split("\t")[1]) for l in open(f"{out}/steps.tsv") if int(l.split("\t")[5]) == 0]
    pk = [p for p in posts if p[0] >= warm]
    code = lambda c: sum(1 for p in pk if str(p[4]) == c)  # noqa: E731
    n5 = sum(1 for p in pk if str(p[4]).isdigit() and int(p[4]) >= 500)
    summ = (f"N={n} steps={steps - warm} step_median={pct(walls, 0.5):.3f} step_max={max(walls):.3f} ask_p50={pct([r[4] for r in keep], 0.5):.3f} "
            f"ask_p95={pct([r[4] for r in keep], 0.95):.3f} asks={len(keep)} posts={len(pk)} rounds_mean={sum(r[3] for r in keep) / max(1, len(keep)):.2f} "
            f"errors={sum(1 for r in keep if r[5])} http429={code('429')} http5xx={n5} exc={code('EXC')} "
            f"completion_tok_mean={sum(p[7] for p in pk) / max(1, len(pk)):.1f}")
    open(f"{out}/summary.txt", "w").write(summ + "\n")
    print(summ)


if __name__ == "__main__":
    main()
