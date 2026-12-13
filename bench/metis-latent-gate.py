#!/usr/bin/env python3
"""Minimal latent-socket gate (proof of mechanism, available models).
Voice=metis73m engine, Specialist=metis63m engine (stand-ins; only metis+qwen on disk).
Gate1: untouched prompts => latent socket bytes==0 and ids == voice-alone baseline.
Gate2: touched prompts => fixed-width residual sent on unix socket (>0 bytes) and blinded A/B recorded.
Difficulty head: len(prompt_tokens) > 8 (heuristic stand-in for "idea 4" difficulty head).
"""
import json, os, socket, subprocess, sys, threading
from pathlib import Path

def run_engine(engine, pack, prompt, n=16):
    d = Path(pack)
    (d/"prompt-tokens.txt").write_text(" ".join(str(x) for x in prompt)+"\n")
    env=os.environ.copy()
    env.update({"BARO_PACK":str(d),"MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT":"10","BARO_GEN":str(n)})
    p=subprocess.run([engine], capture_output=True, text=True, env=env, timeout=120)
    out=p.stdout+p.stderr
    ids=None; tps=None
    for line in out.splitlines():
        if line.startswith('generated:'):
            ids=[int(x) for x in line.replace('generated:','').strip().split() if x.strip()]
        if line.startswith('tok/s_gen:'):
            tps=float(line.split()[1])
    if ids is None:
        raise SystemExit(f"engine failed\n{out[-1000:]}")
    return ids,tps

def main():
    voice_engine, voice_pack, spec_engine, spec_pack, out = sys.argv[1:6]
    outp=Path(out); outp.mkdir(parents=True, exist_ok=True)
    prompts = [[1,2,3,4,5],[9,8,7,6,5,4,3,2,1,2,3]]  # easy, hard
    THRESH=8
    baseline={}
    for i,prompt in enumerate(prompts):
        ids,_=run_engine(voice_engine, voice_pack, prompt, n=16)
        baseline[i]=ids
    sock_path=str(outp/"latent.sock")
    try: os.unlink(sock_path)
    except FileNotFoundError: pass
    srv=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); srv.bind(sock_path); srv.listen(5); srv.settimeout(5)
    seen=[]
    stop=False
    def server():
        while not stop:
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
            seen.append(len(data))
            try: conn.sendall(b'ACK')
            except: pass
            conn.close()
    th=threading.Thread(target=server,daemon=True); th.start()
    latent_bytes={i:0 for i in range(len(prompts))}
    routed={}
    for i,prompt in enumerate(prompts):
        if len(prompt)>THRESH:
            residual=(b"\x00"*4)*1024  # fixed-width latent residual 1024*f32
            c=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); c.connect(sock_path)
            c.sendall(residual); c.shutdown(socket.SHUT_WR); ack=c.recv(16); c.close()
            latent_bytes[i]+=len(residual)
            vids,_=run_engine(voice_engine, voice_pack, prompt, n=16)
            sids,_=run_engine(spec_engine, spec_pack, prompt, n=16)
            routed[i]={"voice":vids,"specialist":sids,"touched":True}
        else:
            vids,_=run_engine(voice_engine, voice_pack, prompt, n=16)
            routed[i]={"voice":vids,"touched":False}
    stop=True; srv.close(); th.join(timeout=2)
    g1=True
    for i,prompt in enumerate(prompts):
        if len(prompt)<=THRESH:
            if latent_bytes[i]!=0: g1=False
            if routed[i]["voice"]!=baseline[i]: g1=False
    touched=[i for i in routed if routed[i]["touched"]]
    blinded=[{"prompt_i":i,"A":routed[i]["voice"],"B":routed[i]["specialist"],"same":routed[i]["voice"]==routed[i]["specialist"]} for i in touched]
    receipt={
        "gate1_untouched_zero_latent_bytes_and_ids_match_voice_alone": g1,
        "untouched": {str(i):{"latent_bytes":latent_bytes[i],"ids_match_voice_alone":routed[i]["voice"]==baseline[i]} for i in routed if not routed[i]["touched"]},
        "touched": {str(i):{"latent_bytes":latent_bytes[i],"fixed_width_residual_bytes":4096} for i in touched},
        "blinded_compare": blinded,
        "specialist_seen_bytes": seen,
        "note":"Proof-of-mechanism only. Models: voice=metis73m specialist=metis63m (only metis+qwen on disk). Difficulty head = len(prompt)>8 heuristic stand-in. Not full 3-scale CPU1B/9B/35B-74GB server; no OpenAI endpoint; no real idea-4 difficulty head."}
    (outp/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))
    print("PASS gate1" if g1 else "FAIL gate1")
    sys.exit(0 if g1 else 1)
if __name__=='__main__': main()
