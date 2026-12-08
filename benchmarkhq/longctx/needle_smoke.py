#!/usr/bin/env python3
import argparse, json, random, urllib.request

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    ap.add_argument('--context', type=int, default=16384)
    ap.add_argument('--needle', default='The secret passcode is 74291.')
    ap.add_argument('--question', default='What is the secret passcode? Reply with the number only.')
    args = ap.parse_args()
    filler = 'lorem ipsum dolor sit amet ' * max(1, args.context // 6)
    prompt = filler[:args.context] + '\n' + args.needle + '\n' + filler[:2000] + '\n' + args.question
    body = json.dumps({'model':'baro','messages':[{'role':'user','content':prompt}],'max_tokens':32,'temperature':0}).encode()
    req = urllib.request.Request(args.base_url.rstrip('/') + '/chat/completions', data=body, headers={'Content-Type':'application/json'})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
        msg = resp['choices'][0]['message']['content']
        ok = '74291' in msg
        print(json.dumps({'ok': ok, 'answer': msg, 'context_target': args.context}))
    except Exception as e:
        print(json.dumps({'ok': False, 'error': str(e), 'context_target': args.context}))

if __name__ == '__main__':
    main()
