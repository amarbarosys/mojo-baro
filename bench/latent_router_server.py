#!/usr/bin/env python3
"""Minimal 1-endpoint latent-residual router (proof-of-mechanism).
Maps (available models only): reflex=heuristic, voice=VOICE_ENGINE (metis73m role), specialist=SPEC_ENGINE (metis63m role).
Difficulty head: pluggable hook; default idea-4 stand-in heuristic (len(prompt_tokens)>THRESH).
Untouched: zero bytes on latent socket; ids match voice-alone.
Touched: fixed-width latent_ipc-style message (256B header + 64B handle = 320B, MSG_BYTES) sent over unix socket; specialist invoked.
"""
import json, os, socket, subprocess, threading, time, struct
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

VOICE_ENGINE=os.environ['VOICE_ENGINE']; VOICE_PACK=os.environ['VOICE_PACK']
SPEC_ENGINE=os.environ['SPEC_ENGINE']; SPEC_PACK=os.environ['SPEC_PACK']
SOCK=os.environ.get('LATENT_SOCK','/tmp/opencode/latent-router.sock')
THRESH=int(os.environ.get('DIFFICULTY_THRESH','8'))
N_GEN=int(os.environ.get('N_GEN','16'))
MSG_BYTES=256+64  # matches serve/latent_ipc.MSG_BYTES (LATENT_HEADER_SIZE+HANDLE_BYTES)
STATE={'latent_bytes_total':0,'latent_bytes_by_req':{},'touched':{},'seen':[]}

def run_engine(engine, pack, prompt, n):
    d=Path(pack); (d/'prompt-tokens.txt').write_text(' '.join(map(str,prompt))+'\n')
    env=os.environ.copy(); env.update({'BARO_PACK':str(d),'MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT':'10','BARO_GEN':str(n)})
    p=subprocess.run([engine],capture_output=True,text=True,env=env,timeout=120)
    out=p.stdout+p.stderr; ids=None
    for line in out.splitlines():
        if line.startswith('generated:'): ids=[int(x) for x in line.replace('generated:','').strip().split()]
    if ids is None: raise RuntimeError(out[-800:])
    return ids

def make_latent_msg(prompt_tokens, touched):
    # fixed-width header (256 bytes): magic 'BAROLAT\0', kind, dtype, pos, prefix_hash etc (minimal)
    hdr=bytearray(256)
    hdr[0:8]=b'BAROLAT\0'
    hdr[8]=1  # kind KV_PAGES
    hdr[9]=1  # dtype f32
    struct.pack_into('<I', hdr, 12, len(prompt_tokens))  # pos-ish field
    struct.pack_into('<Q', hdr, 16, sum(prompt_tokens) & ((1<<64)-1))  # prefix hash stand-in
    handle=bytes(64)
    return bytes(hdr)+handle

def specialist_worker():
    try: os.unlink(SOCK)
    except FileNotFoundError: pass
    srv=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); srv.bind(SOCK); srv.listen(16); srv.settimeout(1)
    STATE['_srv']=srv
    while not STATE.get('stop'):
        try: conn,_=srv.accept()
        except socket.timeout: continue
        data=b''
        conn.settimeout(2)
        try:
            while True:
                ch=conn.recv(4096)
                if not ch: break
                data+=ch
        except socket.timeout: pass
        STATE['seen'].append(len(data))
        conn.sendall(b'ACK'); conn.close()
    srv.close()

def difficulty_head_idea4(prompt_tokens):
    # idea-4 hook (stand-in): deterministic difficulty signal; replace with 9B head score.
    return len(prompt_tokens)>THRESH

class Hnd(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path!='/v1/chat/completions': self.send_response(404); self.end_headers(); return
        n=int(self.headers.get('Content-Length','0')); body=json.loads(self.rfile.read(n))
        prompt=body.get('prompt_tokens') or [1,2,3,4,5]; rid=body.get('id','r')
        touch=difficulty_head_idea4(prompt)
        STATE['touched'][str(rid)]=touch
        if not touch:
            ids=run_engine(VOICE_ENGINE,VOICE_PACK,prompt,N_GEN)
            STATE['latent_bytes_by_req'][str(rid)]=0
            resp={'id':rid,'object':'chat.completion','ids':ids,'touched':False,'latent_bytes':0}
        else:
            msg=make_latent_msg(prompt, True)
            assert len(msg)==MSG_BYTES
            c=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); c.connect(SOCK); c.sendall(msg); c.shutdown(socket.SHUT_WR); c.recv(16); c.close()
            STATE['latent_bytes_total']+=len(msg); STATE['latent_bytes_by_req'][str(rid)]=len(msg)
            ids=run_engine(SPEC_ENGINE,SPEC_PACK,prompt,N_GEN)
            resp={'id':rid,'object':'chat.completion','ids':ids,'touched':True,'latent_bytes':len(msg),'latent_msg_bytes':MSG_BYTES}
        b=json.dumps(resp).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass

if __name__=='__main__':
    th=threading.Thread(target=specialist_worker,daemon=True); th.start(); time.sleep(0.1)
    srv=HTTPServer(('127.0.0.1',int(os.environ.get('PORT','8199'))),Hnd)
    print('READY',flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    STATE['stop']=True
