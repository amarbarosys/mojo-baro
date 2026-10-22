"""Conditioning probe for a latent oracle case: max|torch fp32 grad - fp64 grad| / max|fp64 grad| per group.

Usage: LAT_D=.. LAT_H=8 ORACLE_CASE=.. .work/oracle-venv/bin/python -P tools/miniagi_f64_cond.py CASE_DIR
A case whose fp32 oracle already misses 1e-4 here cannot judge the fp32 1e-4 parity bar.
"""
import sys, importlib.util, numpy as np, torch
case = sys.argv[1]
spec = importlib.util.spec_from_file_location("o", "tools/miniagi_latent_oracle.py"); o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
ld = lambda n: torch.from_numpy(np.fromfile(f"{case}/{n}.f32", np.float32))
b = int(ld("b")[0]); kinds = [int(x) for x in ld("kinds")]; S = len(kinds)
ids = ld("ids").view(S, b).T.long(); tgt = ld("tgt").view(S, b).T.long(); w = ld("w").view(S, b).T
g32 = ld("grad").double()
p = ld("params").double().requires_grad_()
o.loss_of(p, ids, tgt, w.double(), kinds).backward()
g = p.grad
names = dict(embed=(0, o.V*o.D), layer0=(o.V*o.D, o.V*o.D+o.LAYER), layer1=(o.V*o.D+o.LAYER, o.GF), final_gain=(o.GF, o.PAUSE))
for n,(s,e) in names.items():
    print(n, f"{((g32[s:e]-g[s:e]).abs().max()/g[s:e].abs().max()).item():.3e}")
