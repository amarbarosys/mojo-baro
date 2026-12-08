#!/usr/bin/env python3
"""Qwen harness loop standard: qwen works -> verify -> on wrong send fix+sleep -> retry until right."""
from __future__ import annotations
import json, os, sys, time, urllib.request, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
CASES = ROOT / "cases.jsonl"
LESSONS = ROOT / "lessons.md"
ROUNDS = ROOT / "rounds"
BRAIN_NOTE = pathlib.Path.home() / "Brain/mojo-baro/notes/2026-12-08-qwen-harness-loop-method.md"
SINDEX = pathlib.Path.home() / "Brain/SINDEX/mojo-baro.md"
ENDPOINT = os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1/completions")
MODEL = os.environ.get("QWEN_MODEL", "local")

SYSTEM = """You are Qwen4 (champion + loop adapter) working inside mojo-baro harness.
You must use available resources naturally: codebase-memory MCP (search_graph/get_code_snippet) for code nav, coios-hub/brainnet recall for memory, amarbaro-devtools for web, iTools/skills for tasks, gpu-wait for GPU, bench gates for parity/perf.
Rules:
- Do the work. No vague claims.
- Use exact format requested.
- If evidence is missing, say UNVERIFIED.
- Prefer concrete values/commands/file lines over prose.
- Stress KV cache/latent state in perf/debug: note tmax/warm/cache-hit/miss/nosync/loop adapter.
"""


def call_qwen(prompt: str, max_tokens: int = 220) -> str:
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stop": ["<|im_end|>"]}).encode()
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=180).read())
            return (r.get("choices") or [{}])[0].get("text", "").strip()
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


def load_lessons() -> str:
    if LESSONS.exists():
        return LESSONS.read_text().strip()
    return ""


def save_lesson(case_id: str, wrong: str, fix: str) -> None:
    LESSONS.parent.mkdir(parents=True, exist_ok=True)
    prev = load_lessons()
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    entry = f"\n## lesson {case_id} {ts}\n- wrong: {wrong[:300]}\n- fix: {fix[:500]}\n"
    LESSONS.write_text((prev + entry).strip() + "\n")
    # brain + sindex update every wrong step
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
    except Exception:
        pass


def verify(case: dict, out: str) -> tuple[bool, str]:
    low = out.lower()
    claim = str(case["expect_claim"]).lower()
    # claim line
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


def run_case(case: dict, max_rounds: int = 5) -> dict:
    lessons = load_lessons()
    history = []
    for i in range(1, max_rounds + 1):
        prompt = SYSTEM
        if lessons:
            prompt += "\nConsolidated lessons (sleep memory):\n" + lessons + "\n"
        prompt += "\nTask:\n" + case["prompt"] + "\n\nAnswer now."
        out = call_qwen(prompt)
        ok, reason = verify(case, out)
        history.append({"round": i, "ok": ok, "reason": reason, "output": out})
        if ok:
            return {"id": case["id"], "status": "pass", "rounds": i, "history": history}
        # wrong -> instant fix + consolidation sleep
        fix = f"For case {case['id']} you must output CLAIM: {case['expect_claim']} and include evidence containing {case.get('expect_contains',[])}. Do not echo schema. Be direct."
        save_lesson(case["id"], reason + " | " + out.replace("\n"," ")[:200], fix)
        lessons = load_lessons()  # consolidated sleep: reload memory
        print(f"  sleep: consolidated lesson for {case['id']} round {i} -> retry")
        time.sleep(0.2)
    return {"id": case["id"], "status": "fail", "rounds": max_rounds, "history": history}


def main() -> int:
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
