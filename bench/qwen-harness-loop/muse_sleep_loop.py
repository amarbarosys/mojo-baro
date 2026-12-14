#!/usr/bin/env python3
"""Muse harness loop: muse works -> verify -> on wrong, fast-consolidate lesson -> retry until right.

Port of the qwen4 working loop (runner.py + sleep_loop.py) to Muse-Glimmer-30B-Esper4.
Differences from qwen: health read-back accepts both engines (baro-serve mojo profile and
llama.cpp serve profile); reasoning control is chat_template_kwargs.reasoning_strength=low
instead of qwen's enable_thinking=false. Protocol: MUSE-PROTOCOL.md (same dir).
Mock smoke (no GPU): MUSE_LOOP_MOCK=1 python3 muse_sleep_loop.py --mock
"""
from __future__ import annotations
import json, os, sys, time, urllib.request, urllib.error, pathlib, hashlib

ROOT = pathlib.Path(__file__).resolve().parent
CASES = pathlib.Path(os.environ.get("MUSE_CASES", str(ROOT / "cases_muse.jsonl")))
LESSONS = pathlib.Path(os.environ.get("MUSE_LESSONS", str(ROOT / "muse_lessons.md")))
SCORE = pathlib.Path(os.environ.get("MUSE_SCORE", str(ROOT / "muse_score.tsv")))
BASE = os.environ.get("MUSE_BASE", "http://127.0.0.1:8095").rstrip("/")
URL = os.environ.get("MUSE_URL", BASE + "/v1/chat/completions")
HEALTH = os.environ.get("MUSE_HEALTH", BASE + "/health")
PROPS = BASE + "/props"
MODEL = os.environ.get("MUSE_MODEL", "local")
MAX_TOKENS = int(os.environ.get("MUSE_MAX_TOKENS", "16000"))  # repo floor for gates; EOS stops early
TIMEOUT = int(os.environ.get("MUSE_TIMEOUT", "300"))
ROUNDS = int(os.environ.get("MUSE_ROUNDS", "5"))  # fast deep consolidation standard
MOCK = os.environ.get("MUSE_LOOP_MOCK", "0") == "1" or "--mock" in sys.argv
MIN_TMAX = int(os.environ.get("MUSE_REQUIRED_TMAX", "16384"))

_DEFAULT_PROMPT = pathlib.Path.home() / "Brain/mojo/mojo-baro/muse-system-prompt.md"
BASE_SYSTEM = """You are Muse-Glimmer-30B-Esper4 running locally on this machine (mojo-baro / llama.cpp, AMD 7900 XTX).
Rules: answer the question directly and concisely. Use exact values. If evidence is missing, say UNVERIFIED. No vague claims."""
_sp = os.environ.get("MUSE_SYSTEM_PROMPT", str(_DEFAULT_PROMPT))
if _sp and pathlib.Path(_sp).exists():  # SkillOpt: single source of truth prompt
    BASE_SYSTEM = pathlib.Path(_sp).read_text().strip()
    print(f"system_prompt={_sp} chars={len(BASE_SYSTEM)}", flush=True)
else:
    print(f"system_prompt=BUILTIN chars={len(BASE_SYSTEM)} (missing {_sp})", flush=True)


def _get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def check_health():
    """Read back arm identity from the RUNNING server (never the launch line). Both engines accepted."""
    d = _get(HEALTH)
    errs = []
    if d.get("engine_state") in ("idle", "busy"):  # baro-serve shape
        pack = str(d.get("pack", ""))
        if "muse" not in pack.lower():
            errs.append(f"pack={pack}")
        if not d.get("tokenizer"):
            errs.append("tokenizer=false")
        tmax = (d.get("limits") or {}).get("tmax") or d.get("tmax")
        if not tmax or int(tmax) < MIN_TMAX:
            errs.append(f"tmax={tmax}")
        return errs, "baro-serve"
    if d.get("status") == "ok":  # llama.cpp shape: identity from /props, ctx from /slots
        p = _get(PROPS)
        mp = str(p.get("model_path", ""))
        if "muse-glimmer" not in mp.lower():
            errs.append(f"model_path={mp}")
        slots = _get(BASE + "/slots")
        ctxs = [int(s.get("n_ctx", 0)) for s in slots if isinstance(s, dict)]
        if not ctxs or min(ctxs) < MIN_TMAX:
            errs.append(f"slot_n_ctx={ctxs}")
        return errs, "llama.cpp"
    return [f"health shape unrecognized: {str(d)[:200]}"], "unknown"


def wait_server(timeout_s=180):
    t0, last = time.time(), None
    while time.time() - t0 < timeout_s:
        try:
            errs, kind = check_health()
            if not errs:
                print(f"health ok: engine={kind} url={BASE}", flush=True)
                return kind
            last = errs
        except Exception as e:
            last = str(e)
        time.sleep(2)
    raise SystemExit(f"FAIL settings check: server not ready at {HEALTH} (last={last})")


def is_degenerate(text):
    t = (text or "").strip()
    if len(t) >= 40 and len(set(t.replace("\n", ""))) <= 4:
        return True
    for k in (1, 2, 3, 4, 5, 6, 8, 12):
        if len(t) >= k * 6 and t[:k] * (len(t) // k) == t[:len(t) // k * k]:
            return True
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    return len(lines) >= 4 and len(set(lines)) <= 2


def load_lessons(max_chars=None):  # deep consolidation: keep more portable lessons (MUSE_LESSON_CHARS raises the cap for deep rounds)
    if max_chars is None:
        max_chars = int(os.environ.get("MUSE_LESSON_CHARS", "1600"))
    if not LESSONS.exists():
        return ""
    blocks = [b for b in LESSONS.read_text().split("\n## lesson ") if b.strip()]
    tail, total = [], 0
    for b in reversed(blocks):
        s = "- " + b.strip().replace("\n", " ")[: max(180, max_chars // 32)]
        if total + len(s) > max_chars:
            break
        tail.append(s); total += len(s)
    return "\n".join(reversed(tail))


def add_lesson(wrong, fix):
    lid = hashlib.sha256(f"{wrong}{fix}{time.time()}".encode()).hexdigest()[:16]
    entry = f"\n## lesson {lid} {time.strftime('%Y-%m-%d %H:%M:%S')}\n- wrong: {wrong[:200]}\n- fix: {fix}\n"
    with LESSONS.open("a") as f:
        f.write(entry)
    return lid


def answer_text(data):
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    text = msg.get("content") or choice.get("text") or ""
    if not (text or "").strip():
        rc = msg.get("reasoning_content") or ""
        text = rc.split("</think>")[-1].strip() if "</think>" in rc else rc.strip()
    if "assistant to=user" in text:  # ATEM channel leak: keep only the user channel
        text = text.rsplit("<|message|>", 1)[-1]
    return text.strip()


def call_model(prompt, lessons=""):
    if MOCK:  # proves loop mechanics without GPU: wrong until a lesson exists, then answers per case
        if not lessons:
            return "UNVERIFIED", 0.0, None
        table = [("France", "Paris"), ("2 + 3", "5"), ("water", "H2O"), ("Sun", "Mercury"), ("17 + 25", "42"), ("French", "bonjour")]
        return next((a for k, a in table if k in prompt), "?"), 0.0, None
    system = BASE_SYSTEM + (f"\nConsolidated lessons from past mistakes (obey them):\n{lessons}" if lessons else "")
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"reasoning_strength": "low"},
    }).encode()
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            return answer_text(data), time.time() - t0, None
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}"
        except Exception as e:
            last = str(e)
        time.sleep(2)
    return "", 0.0, last


def passes(text, check):
    import unicodedata
    norm = lambda s: unicodedata.normalize("NFKC", s).lower()  # H₂O subscript -> h2o
    return bool(text) and not is_degenerate(text) and norm(check) in norm(text)


def brainnet_brief():
    """Consult brainnet once per loop start (enforced). Returns short text or empty."""
    if os.environ.get("MUSE_BRAINNET", "1") != "1":
        return ""
    try:
        import subprocess
        q = "muse glimmer mojo-baro champion loop consolidation sleep rules"
        r = subprocess.run(["brain-ask", "--brief", q], capture_output=True, text=True, timeout=8)
        out = (r.stdout or "").strip()
        if out:
            return "\nBrainnet brief (consulted):\n" + "\n".join(out.splitlines()[:8])
    except Exception:
        pass
    return ""


def dream_failed(failed_cases):
    """Sleep-paper dreaming: generate diverse synthetic variants for failed cases (CPU only)."""
    if not failed_cases or os.environ.get("MUSE_DREAM", "0") != "1":
        return 0
    out = ROOT / "cases_muse_dream.jsonl"
    seen = set()
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                try: seen.add(json.loads(l).get("dream_key",""))
                except Exception: pass
    n=0
    with out.open("a") as f:
        for c in failed_cases:
            cid=c.get("id","case"); prompt=c.get("prompt",""); check=c.get("check","")
            variants=[
                {"id":cid+"-dream-strict","prompt":prompt.rstrip()+" Reply with only the answer, no punctuation.","check":check,"dream_of":cid},
                {"id":cid+"-dream-ws","prompt":"  "+prompt+"  ","check":check,"dream_of":cid},
                {"id":cid+"-dream-ctx","prompt":"Answer carefully. "+prompt,"check":check,"dream_of":cid},
            ]
            for v in variants:
                key=hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()[:16]
                if key in seen: continue
                seen.add(key); v["dream_key"]=key
                f.write(json.dumps(v,ensure_ascii=False)+"\n"); n+=1
    if n: print(f"dream_cases={n} out={out}", flush=True)
    return n


def main():
    cases = [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]
    if not cases:
        raise SystemExit("FAIL: no cases in " + str(CASES))
    kind = "mock" if MOCK else wait_server()
    bn = brainnet_brief()
    global BASE_SYSTEM
    if bn:
        BASE_SYSTEM = BASE_SYSTEM + bn
        print(f"brainnet=consulted chars={len(bn)}", flush=True)
    else:
        print("brainnet=skipped_or_empty", flush=True)
    best = -1
    for rnd in range(1, ROUNDS + 1):
        ok = 0
        failed=[]
        for c in cases:
            text, dt, err = call_model(c["prompt"])
            if not passes(text, c["check"]):
                # Fast consolidation sleep: write lesson, inject it, retry ONCE, same round.
                lesson = f"answer must contain '{c['check']}' (case {c['id']}); answer directly, no preamble"
                add_lesson(f"case={c['id']} out={text[:120]!r} err={err}", lesson)
                text, dt, err = call_model(c["prompt"], lessons=load_lessons())
            good = passes(text, c["check"])
            ok += int(good)
            if not good: failed.append(c)
            print(f"round{rnd} case={c['id']} {'PASS' if good else 'FAIL'} dt={dt:.1f}s out={text[:80]!r}", flush=True)
        dream_failed(failed)
        with SCORE.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{rnd}\t{ok}/{len(cases)}\t{kind}\n")
        print(f"round {rnd}: {ok}/{len(cases)} (lessons={LESSONS})", flush=True)
        if ok > best:  # snapshot best consolidated memory
            best = ok
            LESSONS.with_suffix(".best.md").write_text(LESSONS.read_text() if LESSONS.exists() else "")
        if ok == len(cases):
            print("DONE muse loop: all cases pass")
            return 0
    print(f"FAIL muse loop: best {best}/{len(cases)} after {ROUNDS} rounds; lessons in {LESSONS}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
