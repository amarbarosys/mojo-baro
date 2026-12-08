#!/usr/bin/env python3
"""Mine Claude/Fable/Opus transcript jsonl files into verified tool-use/fix traces."""
from __future__ import annotations
import hashlib, json, os, re
from pathlib import Path

HOME = Path.home()
OUT = Path(__file__).resolve().parent / "mined"
SOURCES = [
    *HOME.glob(".claude/projects/*fable*/*.jsonl"),
    *[p for p in HOME.glob(".claude/projects/**/*.jsonl") if any(x in str(p).lower() for x in ["opus", "fable"])],
    *[p for p in (HOME / "Brain").glob("**/*.jsonl") if any(x in str(p).lower() for x in ["opus", "fable"])],
]

PASS_RE = re.compile(r"\b(exit code 0|exit 0|PASS(?:ED)?|tests? passed|0 failures|build succeeded|all tests pass|error fixed|fixed)\b", re.I)
FAIL_RE = re.compile(r"\b(exit code [1-9]\d*|FAIL(?:ED)?|Traceback|Exception|panic|Segmentation fault|error:)\b", re.I)
ACTION_KEYS = {"tool_use", "command", "bash", "edit", "write", "patch"}
TEXT_KEYS = ("content", "text", "message", "prompt", "result", "output")


def load_jsonl(path: Path):
    try:
        with path.open(errors="ignore") as f:
            for line in f:
                line=line.strip()
                if not line: continue
                try: yield json.loads(line)
                except Exception: continue
    except Exception:
        return


def text_of(obj) -> str:
    if isinstance(obj, str): return obj
    if isinstance(obj, list): return "\n".join(text_of(x) for x in obj)
    if isinstance(obj, dict):
        parts=[]
        for k in TEXT_KEYS:
            if k in obj: parts.append(text_of(obj[k]))
        if "input" in obj and isinstance(obj["input"], dict):
            for k in ("command","file_path","path","pattern","query"): 
                if k in obj["input"]: parts.append(str(obj["input"][k]))
        return "\n".join(p for p in parts if p)
    return ""


def session_of(obj, path: Path) -> str:
    for k in ("session_id","sessionId","session","conversation_id"):
        v=obj.get(k) if isinstance(obj, dict) else None
        if v: return str(v)
    return path.stem


def extract(path: Path):
    rows=[]
    for obj in load_jsonl(path):
        txt=text_of(obj)
        if len(txt) < 20: continue
        has_action = isinstance(obj, dict) and (obj.get("type") in ACTION_KEYS or obj.get("tool") or obj.get("name") or "tool_use" in str(obj.get("type","")))
        has_action = has_action or bool(re.search(r"\b(rg|git|mojo|cargo|python|bash|bench|q4x|curl)\b", txt[:300]))
        mpass = PASS_RE.search(txt)
        mfail = FAIL_RE.search(txt)
        if not (has_action and (mpass or mfail)): continue
        problem = txt[:300].replace("\n"," ").strip()
        action = txt[:300].replace("\n"," ").strip()
        check = (mpass or mfail).group(0) if (mpass or mfail) else ""
        result = "pass" if mpass and not mfail else "fail" if mfail else "unknown"
        rec = {
            "id": hashlib.sha256((str(path)+problem+check).encode()).hexdigest()[:16],
            "source": str(path),
            "session_id": session_of(obj, path),
            "problem": problem,
            "action": action,
            "check": check,
            "result": result,
            "verified": bool(mpass or mfail),
            "tags": [t for t in ["fable","opus"] if t in str(path).lower()],
        }
        rows.append(rec)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen=set(); all_rows=[]
    for p in sorted(set(SOURCES)):
        for r in extract(p):
            k=(r["source"],r["problem"],r["check"])
            if k in seen: continue
            seen.add(k); all_rows.append(r)
    train=[]; hold=[]
    for r in all_rows:
        sid=r["session_id"]
        bucket=int(hashlib.sha256(sid.encode()).hexdigest(),16)%5
        (hold if bucket==0 else train).append(r)
    (OUT/"train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in train))
    (OUT/"holdout.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in hold))
    overlap=set(r["session_id"] for r in train)&set(r["session_id"] for r in hold)
    print(f"total={len(all_rows)} train={len(train)} holdout={len(hold)} overlap={len(overlap)}")
    return 0 if not overlap else 1

if __name__=='__main__':
    raise SystemExit(main())
