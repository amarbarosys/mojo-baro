"""Per-tensor grad error vs fp64 for an oracle case: torch fp32 (case grad.f32) and a Mojo dump (test_latent CASE PREFIX -> PREFIX.f32).

Usage: LAT_D=.. LAT_H=.. [ORACLE_TEMP=..] .work/oracle-venv/bin/python -P tools/miniagi_f64_tensors.py CASE_DIR MOJO_GRAD.f32
"""
import sys, importlib.util, numpy as np, torch
case = sys.argv[1]
spec = importlib.util.spec_from_file_location("o", "tools/miniagi_latent_oracle.py"); o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
ld = lambda n: torch.from_numpy(np.fromfile(f"{case}/{n}.f32", np.float32))
b = int(ld("b")[0]); kinds = [int(x) for x in ld("kinds")]; S = len(kinds)
p = ld("params").double().requires_grad_()
o.loss_of(p, ld("ids").view(S, b).T.long(), ld("tgt").view(S, b).T.long(), ld("w").view(S, b).T.double(), kinds).backward()
g = p.grad; t32 = ld("grad").double(); m32 = torch.from_numpy(np.fromfile(sys.argv[2], np.float32)).double()
D, V, L = o.D, o.V, o.L
parts = [("E", 0, V*D)]
for l in range(L):
    base = V*D + l*o.LAYER
    for k, t in o.views(torch.arange(o.NP, dtype=torch.float64), l).items():
        s = int(t.reshape(-1)[0]); parts.append((f"L{l}.{k}", s, s + t.numel()))
parts.append(("final_gain", o.GF, o.PAUSE))
for n, s, e in parts:
    m = g[s:e].abs().max()
    print(f"{n:12s} torch32-vs-64 {((t32[s:e]-g[s:e]).abs().max()/m).item():.2e}  mojo32-vs-64 {((m32[s:e]-g[s:e]).abs().max()/m).item():.2e}")
