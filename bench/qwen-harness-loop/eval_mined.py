#!/usr/bin/env python3
"""Score local qwen on mined holdout traces (baseline for SKILLOPT)."""
from __future__ import annotations
import json, os, time, urllib.request
from pathlib import Path

import os
ROOT = Path(__file__).resolve().parent
HOLDOUT = Path(os.environ.get("QWEN_CASES", str(ROOT / "mined" / "holdout.jsonl")))
OUT_DIR = Path(os.environ.get("QWEN_ROUNDS", str(ROOT / "rounds")))
SCORE_TSV = OUT_DIR / "score.tsv"
BASELINE = OUT_DIR / "baseline.json"
URL = os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1/chat/completions")
if URL.rstrip("/").endswith("/v1/completions"):
    URL = URL.rstrip("/")[: -len("/v1/completions")] + "/v1/chat/completions"
MODEL = os.environ.get("QWEN_MODEL", "local")
N = int(os.environ.get("EVAL_N", "10"))
MAX_TOKENS = max(512, int(os.environ.get("QWEN_MAX_TOKENS", "512")))
TIMEOUT = 120
FIELDS = ["CLAIM:", "EVIDENCE:", "FIX:", "CHECK:", "VERDICT:"]


def call_model(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    last=None
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            text = msg.get("content") or choice.get("text") or ""
            if not text and msg.get("reasoning_content"):
                rc = msg["reasoning_content"]
                text = rc.split("</think>")[-1].strip() if "</think>" in rc else rc.strip()
            return text, time.time() - t0
        except Exception as e:
            last=e; time.sleep(2)
    raise last


def score(item, text, latency):
    low = text.lower()
    format_ok = all(f.lower() in low for f in FIELDS)
    check_tok = str(item.get("check", "")).strip().lower()
    check_recall = bool(check_tok) and (check_tok in low or check_tok.split()[0] in low)
    return {"format_ok": format_ok, "check_recall": check_recall, "latency_s": round(latency, 3)}


def main():
    items = [json.loads(l) for l in HOLDOUT.read_text().splitlines() if l.strip()][:N]
    rows = []
    for i, item in enumerate(items, 1):
        prompt = (
            "Given problem/action/check/result trace, answer with schema. No markdown fences, no preamble.\n"
            "Example:\nCLAIM: build failed due to missing import\nEVIDENCE: compile error shows missing symbol\nFIX: add import\nCHECK: mojo build file.mojo\nVERDICT: fixed after import\n\n"
            "Now answer for this trace:\n"
            "CLAIM:\nEVIDENCE:\nFIX:\nCHECK:\nVERDICT:\n\n"
            f"Trace:\nproblem: {item.get('problem','')}\naction: {item.get('action','')}\n"
            f"check: {item.get('check','')}\nresult: {item.get('result','')}\n"
        )
        try:
            text, latency = call_model(prompt)
            err = None
        except Exception as e:
            text, latency, err = "", 0.0, str(e)
        s = score(item, text, latency)
        row = {"i": i, "id": item.get("id"), "session_id": item.get("session_id"), **s, "error": err, "output": text[:800]}
        rows.append(row)
        print(i, "format", s["format_ok"], "recall", s["check_recall"], "lat", s["latency_s"])
    summary = {
        "n": len(rows),
        "format_ok_rate": round(sum(r["format_ok"] for r in rows)/max(len(rows),1),3),
        "check_recall_rate": round(sum(r["check_recall"] for r in rows)/max(len(rows),1),3),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows)/max(len(rows),1),3),
    }
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2))
    with SCORE_TSV.open("w") as f:
        f.write("i\tid\tformat_ok\tcheck_recall\tlatency_s\terror\n")
        for r in rows:
            f.write(f"{r['i']}\t{r['id']}\t{int(r['format_ok'])}\t{int(r['check_recall'])}\t{r['latency_s']}\t{(r['error'] or '').replace(chr(9),' ')}\n")
    print("summary", json.dumps(summary))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
