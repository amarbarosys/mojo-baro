#!/usr/bin/env python3
import json, os, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from tokenizers import Tokenizer

MODEL = os.environ.get('BARO_PACK','/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf')
ENGINE = os.environ.get('BARO_ENGINE','.work/q4x-35b-dflash')
TOK = Tokenizer.from_file(os.environ.get('BARO_TOKENIZER','.work/front-text/packs/bos/tokenizer.json'))
PORT = int(os.environ.get('PORT','8788'))

env=os.environ.copy(); env['BARO_SERVE']='1'; env['BARO_PACK']=MODEL
for k,v in {'Q4X_TMAX':'65536','Q4X_SPEC':'0','Q4X_WARM':'.work/q4_40.warm.all','Q4X_WARM_PCT':'98','Q4X_PREFILL':'1','Q4X_CHUNK':'64','Q4X_DEVARG':'1','Q4X_LOOP_DIR':'.work/looped-qwen4-adapter/sushi/default_t3'}.items(): env.setdefault(k,v)
proc=subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
for _ in range(600000):
    line=proc.stdout.readline()
    if not line: raise SystemExit('engine died')
    if line.startswith('{') and json.loads(line).get('ready'):
        print('READY', flush=True); break
    else:
        print(line.rstrip(), flush=True)

def gen_stream(prompt, max_tokens=64):
    ids=TOK.encode(prompt).ids
    req={'id':int(time.time()*1000)%1000000,'prompt':ids,'n':max_tokens,'spec':False,'stop':[]}
    proc.stdin.write(json.dumps(req)+'\n'); proc.stdin.flush()
    bad_tok=None
    for _ in range(200000):
        line=proc.stdout.readline()
        if not line: break
        if not line.startswith('{'): continue
        obj=json.loads(line)
        if obj.get('id')!=req['id']: continue
        if 'tok' in obj:
            tid = int(obj['tok'])
            if tid < 0 or tid >= TOK.get_vocab_size():
                if bad_tok is None:
                    bad_tok = tid
                    print(f'SHIM_INVALID_TOK: {tid}', file=sys.stderr, flush=True)
            elif bad_tok is None:
                yield TOK.decode([tid], skip_special_tokens=False)
        if 'error' in obj:
            print('SHIM_ENGINE_ERROR:', obj, file=sys.stderr, flush=True)
            raise RuntimeError(str(obj['error']))
        if obj.get('done'):
            if bad_tok is not None:
                raise RuntimeError(f'engine emitted invalid token id {bad_tok}')
            break

def gen(prompt, max_tokens=64):
    return ''.join(gen_stream(prompt, max_tokens))

class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b=json.dumps(obj).encode(); self.send_response(code); self.send_header('content-type','application/json'); self.send_header('content-length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path in ('/v1/models', '/models'):
            self._send(200, {'object':'list','data':[{'id':'qwen4-35b-q4x','object':'model','owned_by':'amarbaro'}]})
        elif self.path == '/health':
            self._send(200, {'status':'ok'})
        else:
            self._send(404, {'error':'not found'})
    def do_POST(self):
        n=int(self.headers.get('content-length',0)); body=json.loads(self.rfile.read(n)) if n else {}
        max_tok=int(body.get('max_tokens', body.get('max_completion_tokens', 512)))
        if self.path == '/v1/completions':
            prompt=body.get('prompt','')
            if isinstance(prompt,list): prompt=prompt[0]
            try:
                text=gen(prompt, max_tok)
            except Exception as e:
                self._send(500, {'error':{'message':str(e),'type':'server_error'}}); return
            self._send(200, {'id':'cmpl-baro','object':'text_completion','choices':[{'text':text,'index':0,'finish_reason':'stop'}],'usage':{}})
        elif self.path == '/v1/chat/completions':
            msgs=body.get('messages',[])
            tools=body.get('tools',[])
            parts=[]
            if tools:
                tlist=[t.get('function',t) for t in tools]
                parts.append(f"<|im_start|>system\nYou have tools. To call a tool, output ONLY:\n<tool_call>\n{{\"name\": \"<tool_name>\", \"arguments\": {{...}}}}\n</tool_call>\nTools:\n{json.dumps(tlist)}<|im_end|>")
            for m in msgs:
                c=m.get('content','') or ''
                if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
                if m.get('role')=='tool':
                    parts.append(f"<|im_start|>user\n<tool_response>\n{c}\n</tool_response><|im_end|>")
                else:
                    parts.append(f"<|im_start|>{m.get('role','user')}\n{c}<|im_end|>")
            ctk=body.get('chat_template_kwargs') or {}
            eth=body.get('enable_thinking', ctk.get('enable_thinking', True))
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n" if eth is False else "<|im_start|>assistant\n")
            prompt='\n'.join(parts)
            if body.get('stream'):
                self.send_response(200)
                self.send_header('content-type','text/event-stream')
                self.send_header('cache-control','no-cache')
                self.end_headers()
                in_think=False
                stopped=False
                client_gone=False
                try:
                    for tok in gen_stream(prompt, max_tok):
                        if tok in ('<|im_end|>','<|endoftext|>'):
                            stopped=True
                        if stopped or client_gone:
                            continue
                        if tok == '<think>': in_think=True; continue
                        if tok == '</think>': in_think=False; continue
                        delta={'reasoning_content':tok} if in_think else {'content':tok}
                        chunk={'id':'chatcmpl-baro','object':'chat.completion.chunk','choices':[{'index':0,'delta':delta,'finish_reason':None}]}
                        try:
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush()
                        except OSError:
                            client_gone=True
                    if not client_gone:
                        done={'id':'chatcmpl-baro','object':'chat.completion.chunk','choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}
                        try:
                            self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode()); self.wfile.flush()
                        except OSError:
                            pass
                except Exception as e:
                    if not client_gone:
                        try:
                            self.wfile.write(f"data: {json.dumps({'error':{'message':str(e),'type':'server_error'}})}\n\ndata: [DONE]\n\n".encode()); self.wfile.flush()
                        except OSError:
                            pass
                return
            try:
                text=gen(prompt, max_tok)
            except Exception as e:
                self._send(500, {'error':{'message':str(e),'type':'server_error'}}); return
            msg={'role':'assistant','content':text}
            finish='stop'
            if '<tool_call>' in text:
                import re
                calls=[]
                for idx,m in enumerate(re.finditer(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S)):
                    try:
                        tc=json.loads(m.group(1))
                        calls.append({'id':f'call_{idx}','type':'function','function':{'name':tc['name'],'arguments':json.dumps(tc.get('arguments',{}))}})
                    except Exception:
                        pass
                if calls:
                    msg={'role':'assistant','content':None,'tool_calls':calls}
                    finish='tool_calls'
            self._send(200, {'id':'chatcmpl-baro','object':'chat.completion','choices':[{'index':0,'message':msg,'finish_reason':finish}],'usage':{}})
        else:
            self._send(404, {'error':'not found'})
    def log_message(self,*a): pass

IDLE_S = int(os.environ.get('BARO_IDLE_S', '600'))
last_req = time.monotonic()

class IdleHTTPServer(HTTPServer):
    allow_reuse_address = True
    def service_actions(self):
        if IDLE_S > 0 and time.monotonic() - last_req > IDLE_S:
            proc.terminate()
            raise SystemExit(0)

if os.environ.get('LISTEN_FDS') == '1':
    import socket
    srv = IdleHTTPServer(('127.0.0.1', PORT), H, bind_and_activate=False)
    srv.socket = socket.fromfd(3, socket.AF_INET, socket.SOCK_STREAM)
    srv.socket.listen(5)
else:
    srv = IdleHTTPServer(('127.0.0.1', PORT), H)
srv.timeout = 5
while True:
    srv.handle_request()
    last_req = time.monotonic()
