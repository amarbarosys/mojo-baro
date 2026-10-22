"""Oracle for tools/flash-slim.mojo (numpy + gguf-py, f64 logits).

mkcase DIR SEQLEN CATS [SEED]   synthetic trace (48 layers, skewed ids) and random REF/ARM hidden rows for CATS
                                categories of SEQLEN tokens (REF/ARM rows only for the first 2 rows per category)
keep TRACES SEQLEN [v]COVER CATS IN  the keep set lines exactly as flash-slim keep writes them (without the comment)
gkeep PREFIX K TRACES SEQLEN COVER CATS IN   group keep set lines (without the comment)
groups TRACE SEQLEN NCAT LAYER PARTS   observed intra-part co-activation share and part/category MI (bits)
score GGUF REF ARM N SEQLEN IDS argmax of both arms, KL(REF || ARM) and true-next-token NLL of the first N rows
"""
import sys
import numpy as np

NL, NE, TOPK, H = 48, 512, 10, 2560


def mkcase(d, seqlen, ncat, seed=7):
    rng = np.random.default_rng(seed)
    T = ncat * seqlen
    with open(f"{d}/trace.txt", "w") as f:
        for il in range(NL):
            for t in range(T):
                c = t // seqlen
                w = np.exp(-np.arange(NE) / (20 + 15 * c + il))
                w = np.roll(w, (il * 37 + c * 101) % NE)
                ids = rng.choice(NE, TOPK, replace=False, p=w / w.sum())
                f.write(f"{il} " + " ".join(str(int(i)) for i in ids) + "\n")
    rows = ncat * seqlen
    with open(f"{d}/ids.txt", "w") as f:
        f.write("".join(f"{int(i)}\n" for i in rng.integers(0, 248320, rows)))
    ref = rng.standard_normal((rows, H)).astype(np.float32)
    arm = ref + 0.05 * rng.standard_normal((rows, H)).astype(np.float32)
    ref.tofile(f"{d}/ref.f32")
    arm.tofile(f"{d}/arm.f32")


def keep(traces, seqlen, cover, cats, inc):
    cal = cover.startswith("v")
    c = float(cover[1:] if cal else cover)
    nc = len(cats)
    files = traces.split(",")
    cnt = np.zeros((len(files) * nc, NL, NE), dtype=np.int64)
    for fi, tr in enumerate(files):
        lines = [l for l in open(tr).read().split("\n") if l]
        T = len(lines) // NL
        for k, l in enumerate(lines):
            for e in l.split(" ")[1:]:
                cnt[fi * nc + (k % T) // seqlen, k // T, int(e)] += 1
    g_in = np.array([cats[g % nc] in inc for g in range(cnt.shape[0])])
    even = np.arange(cnt.shape[0]) % 2 == 0
    rank = lambda v: sorted(range(NE), key=lambda e: (-v[e], e))
    for il in range(NL):
        la = cnt[g_in, il].sum(axis=0)
        if cal:
            lf, lv = cnt[g_in & even, il].sum(axis=0), cnt[g_in & ~even, il].sum(axis=0)
            rf, vt, n, acc = rank(lf), lv.sum(), 0, 0
            while n < NE and (n < TOPK or acc < c * vt):
                acc += lv[rf[n]]
                n += 1
        else:
            ra, tot, n, acc = rank(la), la.sum(), 0, 0
            while n < NE and (n < TOPK or acc < c * tot):
                acc += la[ra[n]]
                n += 1
        for e in rank(la)[:n]:
            print(il, e)


def gkeep(prefix, K, traces, seqlen, cover, cats, inc):
    nc = len(cats)
    files = traces.split(",")
    cnt = np.zeros((len(files) * nc, NL, NE), dtype=np.int64)
    for fi, tr in enumerate(files):
        lines = [l for l in open(tr).read().split("\n") if l]
        T = len(lines) // NL
        for k, l in enumerate(lines):
            for e in l.split(" ")[1:]:
                cnt[fi * nc + (k % T) // seqlen, k // T, int(e)] += 1
    g_in = np.array([cats[g % nc] in inc for g in range(cnt.shape[0])])
    for il in range(NL):
        part = [int(l) for l in open(f"{prefix}{il}.k{K}.parts") if l.strip()][:NE]
        part += [-1] * (NE - len(part))
        part = [p if 0 <= p < K else K + e for e, p in enumerate(part)]
        h = cnt[g_in, il].sum(axis=0)
        ph = np.zeros(K + NE, dtype=np.int64)
        for e in range(NE):
            if h[e]:
                ph[part[e]] += h[e]
        order = sorted(range(K + NE), key=lambda q: (-ph[q], q))
        acc, used = 0, set()
        for q in order:
            if acc >= cover * h.sum():
                break
            used.add(q); acc += ph[q]
        for e in range(NE):
            if part[e] in used:
                print(il, e)


def groups(trace, seqlen, ncat, layer, parts):
    part = np.array([int(l) for l in open(parts) if l.strip()] + [0] * NE)[:NE]
    pk = np.array([[int(x) for x in l.split()[1:]] for l in open(trace) if l.strip() and int(l.split()[0]) == layer])
    pp = part[pk]
    iu = np.triu_indices(TOPK, 1)
    intra = (pp[:, iu[0]] == pp[:, iu[1]]).mean()
    cat = np.repeat(np.arange(len(pk)) // seqlen, TOPK)
    j = np.zeros((pp.max() + 1, ncat))
    np.add.at(j, (pp.ravel(), cat), 1)
    pj = j / j.sum(); pa = pj.sum(1, keepdims=True); pc = pj.sum(0, keepdims=True)
    nz = pj > 0
    print("groups", intra, (pj[nz] * np.log2(pj[nz] / (pa @ pc)[nz])).sum())


def score(gguf_path, refp, armp, n, seqlen, idsp):
    import gguf
    r = gguf.GGUFReader(gguf_path)
    t = next(x for x in r.tensors if x.name == "output.weight")
    ref = np.fromfile(refp, dtype=np.float32).reshape(-1, H)[:n].astype(np.float64)
    arm = np.fromfile(armp, dtype=np.float32).reshape(-1, H)[:n].astype(np.float64)
    lr, la = [], []
    for a in range(0, t.data.shape[0], 16384):
        w = gguf.quants.dequantize(t.data[a:a + 16384], t.tensor_type).astype(np.float64)
        lr.append(ref @ w.T)
        la.append(arm @ w.T)
    lr, la = np.concatenate(lr, axis=1), np.concatenate(la, axis=1)
    ids = [int(l) for l in open(idsp) if l.strip()]
    for p in range(n):
        a, b = lr[p], la[p]
        pa = np.exp(a - a.max()); pa /= pa.sum()
        lsa = a - a.max() - np.log(np.exp(a - a.max()).sum())
        lsb = b - b.max() - np.log(np.exp(b - b.max()).sum())
        t = ids[p + 1] if p % seqlen != seqlen - 1 else -1
        print("row", p, "argmax_ref", int(a.argmax()), "argmax_arm", int(b.argmax()), "kl", float((pa * (lsa - lsb)).sum()),
              "nll_ref", float(-lsa[t]) if t >= 0 else 0.0, "nll_arm", float(-lsb[t]) if t >= 0 else 0.0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "mkcase":
        mkcase(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 7)
    elif a[0] == "keep":
        keep(a[1], int(a[2]), a[3], a[4].split(","), a[5].split(","))
    elif a[0] == "gkeep":
        gkeep(a[1], int(a[2]), a[3], int(a[4]), float(a[5]), a[6].split(","), a[7].split(","))
    elif a[0] == "groups":
        groups(a[1], int(a[2]), int(a[3]), int(a[4]), a[5])
    elif a[0] == "score":
        score(a[1], a[2], a[3], int(a[4]), int(a[5]), a[6])
    else:
        sys.exit("FAIL flash-slim-oracle: bad arguments")
