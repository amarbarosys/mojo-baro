#!/usr/bin/env python3
"""Diff PEFT adapter against loop_adapter_mlx. Stdlib+safetensors only."""
from __future__ import annotations
import json, sys
from pathlib import Path
try:
    from safetensors import safe_open
except Exception as e:
    sys.exit(f"safetensors required: {e}")

PEFT = Path('/home/mario/Models/Qwen4-35B-A3B-BARO/adapters/dpo_oasst1')
LOOP = Path('/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter')


def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def tensor_info(p: Path):
    info={}
    try:
        fw='pt'
        with safe_open(str(p), framework=fw) as f:
            for k in f.keys():
                t=f.get_tensor(k); info[k]={'shape':list(t.shape),'dtype':str(t.dtype)}
        return info
    except Exception:
        pass
    try:
        from safetensors import SafetensorError
    except Exception:
        SafetensorError=Exception
    # metadata-only fallback
    try:
        with open(p,'rb') as fh:
            header_len=int.from_bytes(fh.read(8),'little')
            import json as _json
            header=_json.loads(fh.read(header_len))
        for k,v in header.items():
            if k=='__metadata__': continue
            info[k]={'shape':v.get('shape',[]),'dtype':v.get('dtype','?')}
        return info
    except Exception:
        pass
    with safe_open(str(p), framework='numpy') as f:
        for k in f.keys():
            t=f.get_tensor(k); info[k]={'shape':list(t.shape),'dtype':str(t.dtype)}
    return info


def main():
    reasons=[]
    pcfg=load_json(PEFT/'adapter_config.json')
    lcfg=load_json(LOOP/'loop_adapter_mlx.json')
    print('== peft config ==')
    if not pcfg: print('MISSING'); reasons.append('missing peft config')
    else:
        for k in ['base_model_name_or_path','r','lora_alpha','target_modules','task_type','peft_type']:
            if k in pcfg: print(k+':', pcfg[k])
    print('\n== loop config ==')
    if not lcfg: print('MISSING'); reasons.append('missing loop config')
    else:
        for k,v in list(lcfg.items())[:20]: print(f'{k}: {v}')
    pw=PEFT/'adapter_model.safetensors'
    lw=LOOP/'loop_adapter_mlx.safetensors'
    pi=li=None
    print('\n== peft tensors ==')
    if pw.exists():
        pi=tensor_info(pw); print('count',len(pi))
        for i,(k,v) in enumerate(pi.items()):
            if i<12: print(k,v['shape'],v['dtype'])
    else:
        print('MISSING',pw); reasons.append('missing peft safetensors')
    print('\n== loop tensors ==')
    if lw.exists():
        li=tensor_info(lw); print('count',len(li))
        for i,(k,v) in enumerate(li.items()):
            if i<12: print(k,v['shape'],v['dtype'])
    else:
        print('MISSING',lw); reasons.append('missing loop safetensors')

    # compat checks
    if pcfg and lcfg:
        pr, pa = pcfg.get('r'), pcfg.get('lora_alpha')
        # loop config may use different names
        lr = lcfg.get('r') or lcfg.get('rank')
        la = lcfg.get('lora_alpha') or lcfg.get('alpha')
        if lr is not None and pr!=lr: reasons.append(f'rank mismatch peft={pr} loop={lr}')
        if la is not None and pa!=la: reasons.append(f'alpha mismatch peft={pa} loop={la}')
        ptm=set(pcfg.get('target_modules') or [])
        ltm=set(lcfg.get('target_modules') or [])
        if ltm and ptm and not ptm.intersection(ltm): reasons.append('target_modules disjoint')
    if pi and li:
        pdtypes={v['dtype'] for v in pi.values()}
        ldtypes={v['dtype'] for v in li.values()}
        print('\n== summary ==')
        print('peft_dtypes',sorted(pdtypes),'loop_dtypes',sorted(ldtypes))
        print('peft_layers',len(pi),'loop_layers',len(li))
        # rough base compatibility from names
        pnames=' '.join(list(pi.keys())[:5]).lower()
        lnames=' '.join(list(li.keys())[:5]).lower()
        if ('qwen3.6' in json.dumps(pcfg).lower() or 'qwen3.6' in pnames) and ('qwen4' in lnames or 'qwen4' in json.dumps(lcfg).lower()):
            reasons.append('base model naming drift (qwen3.6 vs qwen4) - verify tensor shapes before stacking')

    ok = len(reasons)==0
    print('\nRESULT:', 'COMPAT_PASS' if ok else 'COMPAT_FAIL')
    for r in reasons: print('-', r)
    return 0 if ok else 2

if __name__=='__main__':
    raise SystemExit(main())
