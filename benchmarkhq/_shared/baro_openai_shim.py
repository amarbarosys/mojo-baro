#!/usr/bin/env python3
import json, os, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from tokenizers import Tokenizer

MODEL = os.environ.get('BARO_PACK','/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf')
ENGINE = os.environ.get('BARO_ENGINE','.work/q4x-35b-dflash')
TOK = Tokenizer.from_file(os.environ.get('BARO_TOKENIZER','.work/front-text/packs/bos/tokenizer.json'))
PORT = int(os.environ.get('PORT','8787'))

env=os.environ.copy(); env['BARO_SERVE']='1'; env['BARO_PACK']=MODEL
for k,v in {'Q4X_TMAX':'2048','Q4X_SPEC':'0','Q4X_WARM':'.work/q4_40.warm','Q4X_WARM_PCT':'95','Q4X_PREFILL':'1','Q4X_CHUNK':'64','Q4X_DEVARG':'1'}.items(): env.setdefault(k,v)
proc=subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
for _ in range(600000):
    line=proc.stdout.readline()
    if not line: raise SystemExit('engine died')
    if line.startswith('{') and json.loads(line).get('ready'):
        print('READY', flush=True); break

def gen(prompt, max_tokens=64):
    ids=TOK.encode(prompt).ids
    req={'id':int(time.time()*1000)%1000000,'prompt':ids,'n':max_tokens,'spec':False,'stop':[]}
    proc.stdin.write(json.dumps(req)+'\n'); proc.stdin.flush(); out=[]
    for _ in range(200000):
        line=proc.stdout.readline()
        if not line: break
        if not line.startswith('{'): continue
        obj=json.loads(line)
        if obj.get('id')!=req['id']: continue
        if 'tok' in obj: out.append(int(obj['tok']))
        if obj.get('done') or 'error' in obj: break
    return TOK.decode(out, skip_special_tokens=False)

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n=int(self.headers.get('content-length',0)); body=json.loads(self.rfile.read(n)) if n else {}
        if self.path in ('/v1/completions','/v1/chat/completions'):
            if 'prompt' in body:
                prompt=body['prompt']
                if isinstance(prompt,list): prompt=prompt[0]
            else:
                msgs=body.get('messages',[])
                prompt='\n'.join(m.get('content','') for m in msgs)
            text=gen(prompt, int(body.get('max_tokens',64)))
            resp={'id':'cmpl-baro','object':'text_completion','choices':[{'text':text,'index':0,'finish_reason':'stop'}],'usage':{}}
        else:
            resp={'error':'not found'}
        b=json.dumps(resp).encode(); self.send_response(200); self.send_header('content-type','application/json'); self.send_header('content-length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass

HTTPServer(('127.0.0.1',PORT), H).serve_forever()
