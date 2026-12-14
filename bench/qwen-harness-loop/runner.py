#!/usr/bin/env python3
"""Qwen harness loop standard: qwen works -> verify -> on wrong send fix+sleep -> retry until right."""
from __future__ import annotations
import json, os, sys, time, urllib.request, urllib.error, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
CASES = pathlib.Path(os.environ.get("QWEN_CASES", str(ROOT / "cases.jsonl")))
LESSONS = pathlib.Path(os.environ.get("QWEN_LESSONS", str(ROOT / "lessons.md")))
ROUNDS = pathlib.Path(os.environ.get("QWEN_ROUNDS", str(ROOT / "rounds")))
BRAIN_NOTE = pathlib.Path(os.environ.get("QWEN_BRAIN_NOTE", str(pathlib.Path.home() / "Brain/mojo-baro/notes/2026-12-08-qwen-harness-loop-method.md")))
SINDEX = pathlib.Path(os.environ.get("QWEN_SINDEX", str(pathlib.Path.home() / "Brain/SINDEX/mojo-baro.md")))
ENDPOINT = os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1/chat/completions")
if ENDPOINT.rstrip("/").endswith("/v1/completions"):
    ENDPOINT = ENDPOINT.rstrip("/")[: -len("/v1/completions")] + "/v1/chat/completions"
HEALTH = os.environ.get("QWEN_HEALTH", "http://127.0.0.1:8092/health")
MODEL = os.environ.get("QWEN_MODEL", "local")
MIN_MAX_TOKENS = 512
MAX_TOKENS = max(MIN_MAX_TOKENS, int(os.environ.get("QWEN_MAX_TOKENS", "512")))

REQUIRED = {
    "pack": os.environ.get("REQUIRED_PACK", "/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf"),
    "tmax": int(os.environ.get("REQUIRED_TMAX", "16384")),
    "spec": int(os.environ.get("REQUIRED_SPEC", "2")),
    "prefill": int(os.environ.get("REQUIRED_PREFILL", "0")),
    "loop": int(os.environ.get("REQUIRED_LOOP", "1")),
    "loop_depth": int(os.environ.get("REQUIRED_LOOP_DEPTH", "1")),
    "warm": os.environ.get("REQUIRED_WARM", "/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm"),
    "kv_quant": os.environ.get("REQUIRED_KV_QUANT", "f32"),
}

PROMPT_PATH = pathlib.Path(os.environ.get("QWEN_SYSTEM_PROMPT", str(pathlib.Path.home() / "Brain/mojo-baro/qwen4-system-prompt.md")))
BASE_SYSTEM = PROMPT_PATH.read_text().strip() if PROMPT_PATH.exists() else "You are Qwen4 running natively on Mojo-Baro."
_ctx_file = pathlib.Path(os.environ.get("QWEN_CONTEXT_FILE", str(ROOT.parent.parent / ".work" / "qwen-context.txt")))
if _ctx_file.exists():
    BASE_SYSTEM += "\n" + _ctx_file.read_text().strip()
SYSTEM = BASE_SYSTEM + """

Harness task rules:
- Do the work. No vague claims.
- Use exact format requested.
- If evidence is missing, say UNVERIFIED.
- Prefer concrete values/commands/file lines over prose.
- Note tmax/warm/cache-hit/miss/nosync/loop adapter when relevant to perf/debug.
"""


def _field(d, *names):
    for src in (d, d.get("limits") or {}, d.get("q4x") or {}):
        if isinstance(src, dict):
            for n in names:
                if n in src and src[n] is not None:
                    return src[n]
    return None


def _as_int(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    try:
        return int(str(v))
    except Exception:
        return None


def check_health(d):
    errs = []
    if d.get("engine_state") not in ("idle", "busy"):
        errs.append(f"engine_state={d.get('engine_state')}")
    if d.get("pack") != REQUIRED["pack"]:
        errs.append(f"pack={d.get('pack')}")
    if not d.get("tokenizer"):
        errs.append("tokenizer=false")
    tmax = _field(d, "tmax")
    if tmax is None:
        errs.append("tmax: missing from /health")
    elif _as_int(tmax) != REQUIRED["tmax"]:
        errs.append(f"tmax={tmax}")
    for label, names, want in (
        ("spec", ("spec_k", "spec"), REQUIRED["spec"]),
        ("prefill", ("prefill",), REQUIRED["prefill"]),
        ("loop", ("loop", "loop_mix"), REQUIRED["loop"]),
        ("loop_depth", ("loop_depth",), REQUIRED["loop_depth"]),
    ):
        v = _field(d, *names)
        if v is None:
            errs.append(f"{label}: missing from /health")
        elif _as_int(v) != want:
            errs.append(f"{label}={v}")
    warm = _field(d, "warm")
    if warm is None:
        errs.append("warm: missing from /health")
    elif isinstance(warm, str):
        if not warm or not (warm == REQUIRED["warm"] or warm.endswith(pathlib.PurePosixPath(REQUIRED["warm"]).name) or REQUIRED["warm"].endswith(warm)):
            errs.append(f"warm={warm}")
    elif warm is not True:
        errs.append(f"warm={warm}")
    kvq = _field(d, "kv_quant", "kv")
    if kvq is None:
        errs.append("kv_quant: missing from /health")
    else:
        norm = {"float32": "f32", "0": "f32", "1": "bf16"}.get(str(kvq), str(kvq))
        if norm != REQUIRED["kv_quant"]:
            errs.append(f"kv_quant={kvq}")
    return errs


def health_gate():
    with urllib.request.urlopen(HEALTH, timeout=5) as r:
        d = json.loads(r.read().decode())
    errs = check_health(d)
    if errs:
        raise SystemExit("FAIL health gate: " + "; ".join(errs))
    return d


def call_qwen(prompt: str, max_tokens: int = MAX_TOKENS) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max(MIN_MAX_TOKENS, max_tokens),
        "stop": ["<|im_end|>"],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=180).read())
            choice = (r.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = (msg.get("content") or choice.get("text") or "").strip()
            if not text:
                rc = msg.get("reasoning_content") or ""
                if "</think>" in rc:
                    text = rc.split("</think>")[-1].strip()
                elif rc.strip():
                    text = rc.strip()
            return text
        except urllib.error.HTTPError as e:
            try:
                err = e.read().decode(errors="ignore")
            except Exception:
                err = str(e)
            return f"__HTTP_{e.code}__ {err}"
        except Exception as e:
            last = e
            time.sleep(2)
    raise last


def load_lessons(max_entries=8, max_chars=4000) -> str:
    if LESSONS.exists():
        blocks = [b for b in LESSONS.read_text().strip().split("\n## lesson ") if b.strip()]
        text = "\n## lesson ".join(blocks[-max_entries:]).strip()
        return text[-max_chars:]
    return ""


def save_lesson(case_id: str, wrong: str, fix: str) -> None:
    LESSONS.parent.mkdir(parents=True, exist_ok=True)
    prev = load_lessons(max_entries=1000000, max_chars=100000000) if LESSONS.exists() else ""
    if f"- wrong: {wrong[:300]}\n- fix: {fix[:500]}" in prev:
        return
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    entry = f"\n## lesson {case_id} {ts}\n- wrong: {wrong[:300]}\n- fix: {fix[:500]}\n"
    LESSONS.write_text((prev + entry).strip() + "\n")
    try:
        if BRAIN_NOTE.exists():
            b = BRAIN_NOTE.read_text()
            line = f"- {ts} wrong {case_id}: {wrong[:180]}\n"
            if line not in b:
                BRAIN_NOTE.write_text(b.rstrip()+"\n"+line)
        if SINDEX.exists():
            sx = SINDEX.read_text()
            marker = f"qwen-loop {case_id} wrong->fix"
            if marker not in sx:
                sx_entry = f"\n## {time.strftime('%Y-%m-%d')} {marker}\n- **Context:** bench/qwen-harness-loop auto lesson.\n- **Symptom:** {wrong[:180]}\n- **Failure class:** verify\n- **Missing step:** follow consolidated lesson/schema.\n- **Repair:** {fix[:220]}\n- **Caught by:** runner verify.\n"
                SINDEX.write_text(sx.rstrip()+"\n"+sx_entry)
    except Exception as e:
        print(f"FAIL save_lesson side-update {case_id}: {e}", file=sys.stderr)


def verify(case: dict, out: str) -> tuple[bool, str]:
    low = out.lower()
    claim = str(case["expect_claim"]).lower()
    claim_ok = f"claim: {claim}" in low or f"claim:{claim}" in low
    missing = [s for s in case.get("expect_contains", []) if str(s).lower() not in low]
    if claim_ok and not missing:
        return True, "ok"
    reasons = []
    if not claim_ok:
        reasons.append(f"missing CLAIM: {claim}")
    if missing:
        reasons.append(f"missing evidence tokens: {missing}")
    return False, "; ".join(reasons)


def failure_class(case: dict, out: str) -> str:
    low = out.lower()
    claim = str(case["expect_claim"]).lower()
    if not (f"claim: {claim}" in low or f"claim:{claim}" in low):
        return "claim_mismatch"
    return "missing_evidence"


def run_case(case: dict, max_rounds: int = 5) -> dict:
    lessons = load_lessons()
    history = []
    for i in range(1, max_rounds + 1):
        prompt = ""
        if lessons:
            prompt += "\nConsolidated lessons (sleep memory):\n" + lessons + "\n"
        prompt += "\nTask:\n" + case["prompt"] + "\n\nAnswer now."
        out = call_qwen(prompt)
        ok, reason = verify(case, out)
        history.append({"round": i, "ok": ok, "reason": reason, "output": out})
        if ok:
            return {"id": case["id"], "status": "pass", "rounds": i, "history": history}
        cls = failure_class(case, out)
        fix = "Re-derive the answer from the task evidence and give the exact requested format; do not guess a claim."
        save_lesson(case["id"], cls, fix)
        lessons = load_lessons()
        print(f"  sleep: consolidated lesson ({cls}) for {case['id']} round {i} -> retry")
        time.sleep(0.2)
    return {"id": case["id"], "status": "fail", "rounds": max_rounds, "history": history}


def main() -> int:
    health_gate()
    ROUNDS.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]
    results = []
    for case in cases:
        r = run_case(case)
        results.append(r)
        (ROUNDS / f"{case['id']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
        print(f"{case['id']}: {r['status']} rounds={r['rounds']}")
    summary = {
        "pass": sum(1 for r in results if r["status"] == "pass"),
        "fail": sum(1 for r in results if r["status"] == "fail"),
        "results": [{"id": r["id"], "status": r["status"], "rounds": r["rounds"]} for r in results],
    }
    (ROUNDS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary))
    return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
