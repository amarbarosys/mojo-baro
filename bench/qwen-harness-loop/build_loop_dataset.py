#!/usr/bin/env python3
"""Build tokenized dataset for loop-adapter training (minimal schema)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', default='.work/loop-train')
    ap.add_argument('--val', type=int, default=200)
    ap.add_argument('--src', default='bench/qwen-harness-loop/mined/loop_train.jsonl')
    args=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for line in Path(args.src).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        text=r.get('text') or (r.get('prompt','')+r.get('completion',''))
        ids=tok.encode(text, add_special_tokens=False)
        prompt_ids=tok.encode(r.get('prompt',''), add_special_tokens=False)
        rows.append({'input_ids':ids,'prompt_len':min(len(prompt_ids),len(ids))})
    val=rows[:args.val]; train=rows[args.val:] if len(rows)>args.val else rows
    for name,data in [('train_tokenized.jsonl',train),('val_tokenized.jsonl',val)]:
        with (out/name).open('w') as f:
            for r in data: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps({'train':len(train),'val':len(val),'out':str(out)}))

if __name__=='__main__':
    main()
