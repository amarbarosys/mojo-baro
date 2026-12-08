#!/usr/bin/env python3
import json, os, sys, urllib.request

API = os.environ.get('QWEN_URL', 'http://127.0.0.1:8092/v1/completions')
MODEL = os.environ.get('QWEN_MODEL', 'local')
MAX_TOK = int(os.environ.get('MAX_TOK', '220'))

def ask(prompt, max_tokens=MAX_TOK, stop=None):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    if stop:
        body["stop"] = stop
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    choice = data['choices'][0]
    text = choice.get('text', '')
    if not text:
        msg = choice.get('message', {}) or {}
        text = msg.get('content') or msg.get('reasoning_content') or ''
    return text, data

def is_degenerate(text):
    t = (text or '').strip()
    if len(t) >= 40 and len(set(t.replace('\n', ''))) <= 3:
        return True
    for k in (1,2,3,4,8):
        if len(t) >= k*8 and t[:k]*(len(t)//k) == t[:len(t)//k*k]:
            return True
    return False

def main():
    task = sys.stdin.read()
    prompt = (
        "<|im_start|>system\n"
        "Reasoning effort is set to off.\n"
        "You are a precise code reviewer. Output only the requested fields. No code echo. No guessing. No preamble.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{task}\n"
        "Answer now. Keep each field to one line.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think>\n"
    )
    text, data = ask(prompt, stop=["<|im_end|>"])
    if is_degenerate(text):
        print('[DEGENERATE]')
        sys.exit(2)
    print(text.strip())

if __name__ == '__main__':
    main()
