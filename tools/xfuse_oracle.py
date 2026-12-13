"""Torch (CPU, float64) gradient oracle for miniagi/xfuse: tiny synthetic dataset + check against the trainer.

  python -P tools/xfuse_oracle.py gen DIR [seed]      tiny dataset in the spec 6.6 layout (E.f32 stands in for the speaker pack)
  python -P tools/xfuse_oracle.py check CASE DATA [TOL]   recompute loss and grads of CASE/batch.txt, compare CASE/grad.f32
Venv: the train oracle's (tools/train_oracle.py docstring), never the repo .venv. `xfuse check` runs f32 GEMMs, so the
bar is a plain rel L2 of 1e-4 per tensor (default). Exit 0 = every tensor and both loss terms inside TOL.
"""
import sys
from pathlib import Path

import numpy as np
import torch

NAMES = "gm wp w1 w3 w2 g".split()


def sizes(hm, hs, r):
    return dict(zip(NAMES, [hm, hm * hs, hm * r, hm * r, r * hs, 1]))


def shapes(hm, hs, r):
    return dict(gm=(hm,), wp=(hm, hs), w1=(hm, r), w3=(hm, r), w2=(r, hs), g=(1,))


def kv(path):
    d = {}
    for line in Path(path).read_text().split("\n"):
        for tok in line.split(" "):
            if "=" in tok:
                k, v = tok.split("=", 1)
                d[k] = v
    return d


def gen(root, seed=1):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    hm, hs, vocab = 96, 64, 300
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((vocab, hs)).astype(np.float32)
    A = rng.standard_normal((hs, hm)).astype(np.float32) / np.sqrt(hs)
    lens = [18, 21, 25, 19, 23, 20, 22, 24, 17]
    split = ["train"] * 6 + ["val"] * 3
    tgt = np.concatenate([rng.integers(0, vocab, n) for n in lens]).astype(np.int32)
    rows = (E[tgt] @ A + 0.3 * rng.standard_normal((len(tgt), hm))).astype(np.float32)
    item = np.concatenate([np.full(n, i) for i, n in enumerate(lens)]).astype(np.int32)
    rows.tofile(root / "rows.f32")
    tgt.tofile(root / "tgt.i32")
    item.tofile(root / "item.i32")
    E.tofile(root / "E.f32")
    (root / "items.tsv").write_text("".join(f"tiny{i}\t{split[i]}\t{lens[i]}\t{'0' * 64}\n" for i in range(len(lens))))
    (root / "meta.txt").write_text(f"hm={hm} hs={hs} vocab={vocab} layer=30 member=tiny speaker=tiny src=synthetic n={len(tgt)} embd_f32={root / 'E.f32'}\n")
    print("gen", root, "rows", len(tgt))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def check(case, data, tol=1e-4):
    case, data = Path(case), Path(data)
    meta = kv(data / "meta.txt")
    hm, hs, vocab = int(meta["hm"]), int(meta["hs"]), int(meta["vocab"])
    bt = {}
    lines = (case / "batch.txt").read_text().split("\n")
    for line in lines:
        f = line.split(" ")
        if f and f[0]:
            bt[f[0]] = f[1:]
    r = int(bt["r"][0])
    tau, lam = float(bt["tau"][0]), float(bt["lam"][0])
    dst = np.array([int(x) for x in bt["dst"]])
    src = np.array([int(x) for x in bt["src"]])
    flat = np.fromfile(case / "params.f32", dtype=np.float32)
    want = np.fromfile(case / "grad.f32", dtype=np.float32)
    sz, sh = sizes(hm, hs, r), shapes(hm, hs, r)
    assert flat.size == sum(sz.values()) == want.size, (flat.size, sum(sz.values()), want.size)
    P, off = {}, 0
    for n in NAMES:
        P[n] = torch.tensor(flat[off:off + sz[n]].astype(np.float64)).reshape(sh[n]).requires_grad_(True)
        off += sz[n]
    rows = np.fromfile(data / "rows.f32", dtype=np.float32).reshape(-1, hm)
    tgts = np.fromfile(data / "tgt.i32", dtype=np.int32)
    E = np.fromfile(meta["embd_f32"], dtype=np.float32).reshape(vocab, hs).astype(np.float64)
    Eh = torch.tensor(E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6))
    x = torch.tensor(rows[src].astype(np.float64))
    t = torch.tensor(tgts[dst].astype(np.int64))
    m = x * torch.rsqrt((x * x).mean(1, keepdim=True) + 1e-6) * P["gm"]
    h1, h3 = m @ P["w1"], m @ P["w3"]
    y = m @ P["wp"] + torch.tanh(P["g"]) * ((torch.nn.functional.silu(h1) * h3) @ P["w2"])
    yh = y / torch.clamp(y.norm(dim=1, keepdim=True), min=1e-6)
    z = (yh @ Eh.T) / tau
    ce = torch.nn.functional.cross_entropy(z, t)
    cs = (yh * Eh[t]).sum(1).mean()
    loss = ce + lam * (1 - cs)
    loss.backward()
    bad = []
    off = 0
    for n in NAMES:
        g = P[n].grad.reshape(-1).numpy()
        e = rel(want[off:off + sz[n]].astype(np.float64), g)
        print(f"{n:3s} rel_l2 {e:.3e} {'ok' if e <= tol else 'FAIL'}")
        if e > tol:
            bad.append(n)
        off += sz[n]
    for n, mine, ref in (("ce", float(bt["ce"][0]), float(ce)), ("cos", float(bt["cos"][0]), float(cs))):
        e = abs(mine - ref) / max(abs(ref), 1e-30)
        print(f"{n:3s} rel_err {e:.3e} {'ok' if e <= tol else 'FAIL'}")
        if e > tol:
            bad.append(n)
    print("PASS oracle" if not bad else "FAIL oracle " + " ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4))
    else:
        sys.exit("usage: xfuse_oracle.py gen DIR [seed] | check CASE DATA [TOL]")
