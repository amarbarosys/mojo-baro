#!/usr/bin/env bash
# mat-gate.sh OUT: Matryoshka FFN prefix gate, one gpu-wait job. A model at width m must equal the full-width model whose
# w1 columns >= m are zero (a = 0 -> silu(0) b = 0, so those neurons add nothing): same first-update loss and the same
# gradients on every prefix slice (w1/w3 [:, :m], w2 [:m, :]) and on every non-FFN tensor. Planted fault: m = 1408 vs
# a model zeroed from 1416 must FAIL (8 live extra neurons change the loss).
#   BIN=.work/latent63m/mq512 TOK=.work/tokq INIT=.work/bench/qk/params.f32 miniagi/latent/mat-gate.sh .work/matgate
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); BIN=${BIN:?}; TOK=${TOK:?}; INIT=${INIT:?}; M=${M:-1408}
mkdir -p "$O"
zero() {  # zero w1 columns >= $1 of every layer (63M layout) into $2
python3 -I - "$INIT" "$1" "$2" <<'PY'
import sys, numpy as np
p = np.fromfile(sys.argv[1], dtype=np.float32).copy(); m = int(sys.argv[2])
V, D, FF, L = 8192, 1024, 2816, 5; DD, DF = D * D, D * FF; LAY = 2 * D + 4 * DD + 3 * DF
for l in range(L):
    o = V * D + l * LAY + 2 * D + 4 * DD
    p[o:o + DF].reshape(D, FF)[:, m:] = 0
p.tofile(sys.argv[3])
PY
}
zero "$M" "$O/z.f32"; zero $((M + 8)) "$O/z8.f32"
A="toks 1 4 1 - 32 corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=512 lr=0"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash -c "$BIN $A init=$O/z.f32 ffm=$M gdump=$O/gm.f32 > $O/m.log 2>&1 && $BIN $A init=$O/z.f32 gdump=$O/gf.f32 > $O/f.log 2>&1 && $BIN $A init=$O/z8.f32 gdump=$O/g8.f32 > $O/f8.log 2>&1") || fail run "see $O/*.log"
python3 -I - "$O" "$M" <<'PY' || exit 1
import sys, numpy as np
o, m = sys.argv[1], int(sys.argv[2])
V, D, FF, L = 8192, 1024, 2816, 5; DD, DF = D * D, D * FF; LAY = 2 * D + 4 * DD + 3 * DF
def prefix(g):
    keep = [g[:V * D]]
    for l in range(L):
        b = V * D + l * LAY
        keep.append(g[b:b + 2 * D + 4 * DD])
        f = b + 2 * D + 4 * DD
        keep += [g[f:f + DF].reshape(D, FF)[:, :m].ravel(), g[f + DF:f + 2 * DF].reshape(D, FF)[:, :m].ravel(), g[f + 2 * DF:f + 3 * DF].reshape(FF, D)[:m].ravel()]
    keep.append(g[V * D + L * LAY:V * D + L * LAY + D])
    return np.concatenate(keep)
gm, gf, g8 = (prefix(np.fromfile(f"{o}/{n}.f32", dtype=np.float32)) for n in ("gm", "gf", "g8"))
rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
r, r8 = rel(gm, gf), rel(gm, g8)
print(f"prefix grads: width {m} vs zeroed full rel {r:.4f}; planted (zeroed from {m + 8}) rel {r8:.4f}")
if not np.isfinite(gm).all() or r > 0.05: sys.exit("FAIL prefix: width-m grads differ from the zeroed full model")
if r8 <= r * 1.5: sys.exit("FAIL planted: 8 live extra neurons were not seen")
print("PASS mat-gate")
PY
