#!/usr/bin/env python3
import argparse, json, urllib.request

CASES = [
    {"prompt":"List browser tabs.", "expect":"tabs"},
    {"prompt":"Open https://example.com in a new tab.", "expect":"new"},
    {"prompt":"Read the current page title.", "expect":"read"},
    {"prompt":"Search for 'mojo max' on the web.", "expect":"search"},
    {"prompt":"Click the login button.", "expect":"click"},
]

def call(base_url, prompt):
    body = json.dumps({"model":"baro","messages":[{"role":"user","content":prompt}],"max_tokens":128,"temperature":0}).encode()
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', data=body, headers={'Content-Type':'application/json'})
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    return resp['choices'][0]['message']['content']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    args = ap.parse_args()
    ok = 0
    for c in CASES:
        try:
            out = call(args.base_url, c['prompt'])
            valid = '"name"' in out and '"arguments"' in out
            hit = c['expect'].lower() in out.lower()
            ok += int(valid and hit)
            print(json.dumps({'prompt':c['prompt'],'valid':valid,'hit':hit,'out':out[:200]}))
        except Exception as e:
            print(json.dumps({'prompt':c['prompt'],'valid':False,'hit':False,'error':str(e)}))
    print(json.dumps({'passed':ok,'total':len(CASES)}))

if __name__ == '__main__':
    main()
