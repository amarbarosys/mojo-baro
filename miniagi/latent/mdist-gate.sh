#!/usr/bin/env bash
# mdist-gate.sh OUT: self-taught Matryoshka gate (mdist=L, needs mat=1), ONE gpu-wait job of short runs, nothing else.
#   BASE = the same build from commit d2e5ae1 (before mdist), BIN = the build with mdist. Checks:
#   (1) mdist=0 with mat=1 leaves the updates untouched: params.f32 after 12 updates is byte-identical to BASE, no MDIST lines;
#   (2) mdist=2 kernel self-test (ce_kd_k, fp32 dz): float64 reference at L = 0, 0.5, 1; finite-difference directional derivative of
#       the loss along dz equals |dz| (rel 0.05) at L = 0.5 and 1; teacher = student at L = 1 gives dz = 0 (< 1e-2 of the CE one);
#       a planted unrelated teacher gives dz well above that bound. The run prints "MDIST selftest PASS";
#   (3) schedule: with mat=1 mdist=0.5 over 12 updates every odd update N is a small width (768, 1408, 2048 by N mod 6) that trains
#       on the batch of update N - 1 (same ids checksum), fresh batches differ, and a planted changed checksum must FAIL the comparison;
#   (4) model level, lr=0 so the weights stay put (random init, zinit off, else the FFN adds nothing and teacher = student): the
#       raw gradient of the first small update (gdump) is linear in L: g(0.5) = 0.5 g(1e-6) + 0.5 g(1) within 0.02, g(1) differs from
#       g(1e-6) by more than 0.05 (the KL term acts), and the planted weights 0.9 / 0.1 must FAIL.
#   The spec's parameter-level finite difference is replaced by (2): bf16 weights hide a small parameter step, and the teacher moves
#   with the parameters, so only the logit-level derivative (teacher fixed) is exact; the rest of the chain is grad-gate's job.
#   BIN=.work/latent63m/inv512 BASE=.work/latent63m/inv512-base TOK=.work/tokq miniagi/latent/mdist-gate.sh .work/mdistgate
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; R=$(cd "$(dirname "$0")/../.." && pwd); BIN=${BIN:?}; BASE=${BASE:?}; TOK=${TOK:?}
[ -x "$R/$BIN" ] || [ -x "$BIN" ] || fail bin "$BIN missing"
[ -x "$R/$BASE" ] || [ -x "$BASE" ] || fail bin "$BASE missing"
mkdir -p "$O/base" "$O/off" "$O/on" "$O/st"
C="corpus=$TOK/wiki6g.q.u16 vocab=$TOK/q.vocab seq=512"
T="$C lr=3e-4 warmup=30 zinit=1 cool=0.2 mat=1"
G="$C lr=0 warmup=0 mat=1"
(cd "$R" && gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash -c "
  $BASE toks 12 32 1 $O/base 32 $T > $O/base.log 2>&1 &&
  $BIN toks 12 32 1 $O/off 32 $T mdist=0 > $O/off.log 2>&1 &&
  $BIN toks 1 32 1 - 32 $C mdist=2 > $O/self.log 2>&1 &&
  $BIN toks 12 32 1 $O/on 32 $T mdist=0.5 > $O/on.log 2>&1 &&
  $BIN toks 2 32 1 $O/st/a 32 $G mdist=1e-6 gdump=$O/g0.f32 > $O/g0.log 2>&1 &&
  $BIN toks 2 32 1 $O/st/b 32 $G mdist=0.5 gdump=$O/g5.f32 > $O/g5.log 2>&1 &&
  $BIN toks 2 32 1 $O/st/c 32 $G mdist=1 gdump=$O/g1.f32 > $O/g1.log 2>&1") || fail run "see $O/*.log"
cmp -s "$O/base/params.f32" "$O/off/params.f32" || fail identical "mdist=0 params differ from the build without mdist"
! grep -q '^MDIST' "$O/off.log" || fail off "MDIST lines with mdist=0"
echo "(1) mdist=0 params byte-identical to BASE"
grep -q '^MDIST selftest PASS' "$O/self.log" || fail selftest "no PASS line (see $O/self.log)"
grep '^MDIST selftest' "$O/self.log"
echo "(2) ce_kd_k self-test passed"
check() {  # $1 log: small updates 1,3,..,11 reuse the previous batch at the scheduled width; fresh batches differ
  awk '/^MDIST fresh it/ {f[$4] = $8; nf++} /^MDIST use it/ {w[$4] = $6; u[$4] = $10; nu++}
       END {bad = 0
            for (i = 1; i <= 11; i += 2) {
              want = (i % 6 == 1) ? 768 : (i % 6 == 3) ? 1408 : 2048
              print "it", i, "ffm", w[i], "want", want, "ids", u[i], "previous fresh ids", f[i - 1]
              if (u[i] == "" || u[i] != f[i - 1] || w[i] != want) bad++
            }
            for (i = 2; i <= 10; i += 2) if (f[i] == f[i - 2]) bad++
            if (nf != 6 || nu != 6) bad++
            exit bad ? 1 : 0}' "$1"
}
check "$O/on.log" || fail schedule "a small update did not reuse the previous batch at the scheduled width"
sed -E '/^MDIST use it 5 /s/ids ([0-9]+)/ids 9\1/' "$O/on.log" > "$O/planted.log"
if check "$O/planted.log" > /dev/null; then fail planted "a changed batch checksum was not caught"; fi
echo "(3) small updates reuse the previous batch at 768/1408/2048; planted checksum caught"
python3 -I - "$O" <<'PY' || exit 1
import sys, numpy as np
o = sys.argv[1]
g0, g5, g1 = (np.fromfile(f"{o}/{n}.f32", dtype=np.float32).astype(np.float64) for n in ("g0", "g5", "g1"))
if not all(np.isfinite(g).all() for g in (g0, g5, g1)): sys.exit("FAIL grad: nonfinite gradient")
rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
lin, plant, act = rel(0.5 * g0 + 0.5 * g1, g5), rel(0.9 * g0 + 0.1 * g1, g5), rel(g1, g0)
print(f"gradient linearity in L: rel {lin:.4f} (<= 0.02); planted 0.9/0.1 rel {plant:.4f} (> 0.02); KL term moves the gradient by {act:.4f} (> 0.05)")
if lin > 0.02: sys.exit("FAIL linear: g(0.5) is not the mix of g(1e-6) and g(1)")
if plant <= 0.02: sys.exit("FAIL planted: wrong mixing weights were not seen")
if act <= 0.05: sys.exit("FAIL kl: the KL term does not change the gradient (teacher = student?)")
print("(4) the distilled gradient is linear in L and the KL term acts")
print("PASS mdist-gate")
PY
