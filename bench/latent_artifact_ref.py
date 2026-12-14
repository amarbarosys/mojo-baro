#!/usr/bin/env python3
"""Emit a latent/handoff artifact ref into brain-net (no prompt text, ref only).

Usage:
  python3 bench/latent_artifact_ref.py --agent opencode-main --topic mojo-baro:latent \
    --ref /abs/path/to/manifest.json --text "latent handoff ref"
"""
from __future__ import annotations
import argparse, subprocess, json, os, pathlib, hashlib, time

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--agent', default=os.environ.get('BRAIN_NET_AGENT','unknown'))
    ap.add_argument('--topic', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--text', default='latent artifact ref')
    ap.add_argument('--kind', default='sense')
    args=ap.parse_args()
    p=pathlib.Path(args.ref)
    meta={'ref':str(p), 'exists':p.exists(), 'bytes': p.stat().st_size if p.exists() else 0,
          'sha256': hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() and p.stat().st_size < 50_000_000 else None}
    cmd=['/home/mario/iTools/brain-net/brain-net','emit','--agent',args.agent,'--kind',args.kind,
         '--topic',args.topic,'--text',args.text,'--ref',str(p)]
    r=subprocess.run(cmd,capture_output=True,text=True)
    out={'ok':r.returncode==0,'meta':meta,'emit':(r.stdout or r.stderr).strip()[:300]}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if r.returncode==0 else 2

if __name__=='__main__':
    raise SystemExit(main())
