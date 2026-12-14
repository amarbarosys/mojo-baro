#!/usr/bin/env python3
"""Generate dream-case variants from failed cases (sleep-paper dreaming).

No GPU. Reads score/lessons context and emits candidate JSONL cases.
Dreaming map: generate synthetic self-tasks from failures, keep diverse,
quarantine until verified by a real loop run.
"""
from __future__ import annotations
import json, argparse, pathlib, hashlib, re

ROOT = pathlib.Path(__file__).resolve().parent

def load_jsonl(p: pathlib.Path):
    out=[]
    if not p.exists(): return out
    for line in p.read_text().splitlines():
        line=line.strip()
        if not line: continue
        try: out.append(json.loads(line))
        except Exception: pass
    return out

def variants(case: dict) -> list[dict]:
    cid = case.get('id','case'); prompt=case.get('prompt',''); check=case.get('check','')
    out=[]
    # variant 1: strict one-line answer
    out.append({"id": cid+"-dream-strict", "prompt": prompt.rstrip()+" Reply with only the answer, no punctuation.", "check": check, "dream_of": cid})
    # variant 2: whitespace/noise
    out.append({"id": cid+"-dream-ws", "prompt": "  " + prompt + "  ", "check": check, "dream_of": cid})
    # variant 3: paraphrase wrapper
    out.append({"id": cid+"-dream-ctx", "prompt": "Answer carefully. " + prompt, "check": check, "dream_of": cid})
    # numeric/math: add nearby arithmetic dream if check is int
    if re.fullmatch(r"-?\d+", str(check).strip()):
        try:
            n=int(check)
            a,b = (n-1,1) if n>0 else (n,0)
            out.append({"id": cid+"-dream-math-near", "prompt": f"What is {a} + {b}? Answer with just the number.", "check": str(n), "dream_of": cid})
        except Exception: pass
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cases', default=str(ROOT/'cases_muse.jsonl'))
    ap.add_argument('--out', default=str(ROOT/'cases_muse_dream.jsonl'))
    ap.add_argument('--failed', default='', help='comma-separated case ids; if empty, dream all')
    args=ap.parse_args()
    cases = load_jsonl(pathlib.Path(args.cases))
    failed = {x for x in args.failed.split(',') if x}
    seen=set()
    dreams=[]
    for c in cases:
        if failed and c.get('id') not in failed: continue
        for v in variants(c):
            key = hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()[:16]
            if key in seen: continue
            seen.add(key); v['dream_key']=key
            dreams.append(v)
    out=pathlib.Path(args.out)
    out.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in dreams))
    print(json.dumps({"ok":True,"cases":len(cases),"dreams":len(dreams),"out":str(out)}, ensure_ascii=False))

if __name__=='__main__':
    main()
