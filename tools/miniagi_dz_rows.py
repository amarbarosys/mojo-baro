"""Per-row dL/dz: Mojo dump (test_latent CASE PREFIX -> PREFIX.f32.dz) vs fp64 in the KV-segment formulation.

Usage: LAT_D=.. LAT_H=.. [ORACLE_TEMP=..] .work/oracle-venv/bin/python -P tools/miniagi_dz_rows.py CASE_DIR PREFIX.f32.dz
DZ_PERT=EPS perturbs params by EPS relative (chain sensitivity). DZ_SAVE=PATH writes this run's dz in the dump layout. DZ_FP32=1 runs the same formulation in fp32 (prints torch fp32 vs Mojo instead). Prints, per row, max|mojo - fp64| / max|fp64 row| and the row scale; the first row off localizes the backward error.
"""
import sys

import numpy as np
import torch

sys.argv, case, dzf = sys.argv[:2], sys.argv[1], sys.argv[2]
src = open("tools/miniagi_kv_floor.py").read().split("def grad(")[0]
exec(src)
o.mm = torch.matmul
ld = lambda n: torch.from_numpy(np.fromfile(f"{case}/{n}.f32", np.float32))
b, kinds = int(ld("b")[0]), [int(x) for x in ld("kinds")]
S = len(kinds)
DT = torch.float32 if __import__("os").environ.get("DZ_FP32") == "1" else torch.float64
p = ld("params").to(DT)
if __import__("os").environ.get("DZ_PERT"):
    p = p * (1 + float(__import__("os").environ["DZ_PERT"]) * torch.randn(p.shape, generator=torch.Generator().manual_seed(1), dtype=DT))
p.requires_grad_()
zs = []
orig = o.mm
def mm_keep(a, w):
    out = orig(a, w)
    return out
E = None
ids, tgt, w = ld("ids").view(S, b).T.long(), ld("tgt").view(S, b).T.long(), ld("w").view(S, b).T.to(DT)
torch.set_default_dtype(DT)
def loss_keep(flat):
    Em = flat[: V * D].view(V, D)
    cache, out, r = [None] * L, [], 0
    while r < S:
        if kinds[r] == o.TOK:
            e = r
            while e < S and kinds[e] == o.TOK:
                e += 1
            x = Em[ids[:, r:e]]
        else:
            e = r + 1
            x = (torch.softmax(out[-1][:, -1] / o.TEMP, -1) @ Em)[:, None]
        z = o.mm(segment(flat, x, cache, r), Em.T)
        z.retain_grad()
        out.append(z)
        r = e
    zc = torch.cat(out, 1)
    ce = torch.nn.functional.cross_entropy(zc.reshape(-1, V), tgt.clamp(min=0).reshape(-1), reduction="none").view(b, S)
    return (ce * w * (tgt >= 0)).sum(), out
loss, out = loss_keep(p)
loss.backward()
dz64 = torch.cat([z.grad for z in out], 1)
mz = torch.from_numpy(np.fromfile(dzf, np.float32)).double().view(S, b, V).transpose(0, 1)
print("loss64", loss.item(), "|param grad| max", p.grad.abs().max().item(), "norm", p.grad.norm().item())
for r in range(S):
    s = dz64[:, r].abs().max().item()
    print(f"row {r:2d} kind {kinds[r]} scale {s:.3e} rel {((mz[:, r] - dz64[:, r]).abs().max().item() / max(s, 1e-30)):.2e}")
if __import__("os").environ.get("DZ_SAVE"):
    dz64.transpose(0, 1).float().contiguous().numpy().tofile(__import__("os").environ["DZ_SAVE"])
