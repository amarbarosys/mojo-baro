#!/usr/bin/env bash
# xpert-gate.sh OUT: the gates of the low-rank expert path (lora.mojo), short S512 b4 runs on the real Metis model, inside ONE
# gpu-wait job:  gpu-wait run --vram 12 --mem 16 --timeout 1800 -- bash miniagi/latent/xpert-gate.sh .work/xgate
#   BIN  the trainer with experts (S512, metis-train.sh build line), BASE the same build line from main before the change
#   G1 off = main: no expert knob, 50 updates from zero: params.f32 byte-equal to BASE's
#   G2 B = 0: step-0 logits (zdump) byte-equal to the plain model, plain LoRA and routed (router over {base, expert})
#   G3 oracle (exact=1, B random so every block has a gradient): per block central difference == |g_block| (XFD worst <= FDTOL,
#      the router with a full softmax: under top-k < options a selection flip makes the loss jump, and a central difference
#      keeps those jumps at any eps (their count shrinks with eps, each one grows as 1 / eps), so it cannot judge top-k;
#      no zero block), routed with KL and plain with wo; the planted x2 must fail. Then the bf16 build's expert gradient vs
#      the exact one per block (XGREF worst <= BFTOL); the planted x2 must fail (section 6)
#   G4 frozen base: 20 updates, params.f32 sha == the start's, FRZ line (no base gradient written); two same-seed runs give
#      byte-equal experts; a routed run logs ROUTE lines
#   G5 merge: router-free experts after G4's 20 updates, exact forward with experts vs exact forward of the folded params
#      (max |dz| <= MTOL, the prereg K5a bar 1e-3); a routed merge must be refused; K6a: a second always-on expert
#      added to the loaded one leaves the logits byte-equal (B = 0), and xtrain=1 keeps the loaded one bit for bit
#   Resume with experts: miniagi/latent/resume-gate.sh with XA= (its header), not repeated here.
#   NEV=4: windows of each run's final test_bpb (exact=1 evals are slow; sections 5 and 6 need it under 300 s).
#   ONLY=145 runs a subset of the sections (each job <= 300 s on a shared card: ONLY=12, 3, 6, 45 in four OUT dirs).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; cd "$(dirname "$0")/../.."
BIN=${BIN:-.work/st/bin/new512}; BASE=${BASE:-.work/st/bin/base512}; ZC=${ZC:-.work/st/bin/zcmp}
START=${START:-.work/mx/run/m/params.f32}; C=${C:-.work/mx/mx.u16}; VOC=${VOC:-.work/mx/q.vocab}; V=${V:-8192}
FDTOL=${FDTOL:-0.02}; BFTOL=${BFTOL:-0.05}; MTOL=${MTOL:-1e-3}; ONLY=${ONLY:-123456}
on() { [[ $ONLY == *$1* ]]; }
for f in "$BIN" "$BASE" "$ZC" .work/ckpt; do [ -x "$f" ] || fail input "$f missing"; done
rm -rf "$O"; mkdir -p "$O"
A="corpus=$C vocab=$VOC seq=512"
t() { local n=$1 k=$2; shift 2; mkdir -p "$O/$n"; "$BIN" toks "$k" 4 1 "$O/$n" "${NEV:-64}" $A "$@" > "$O/$n.log" 2>&1 || fail "$n" "$(grep -m1 -E 'FAIL|rror' "$O/$n.log" || tail -1 "$O/$n.log")"; }

# G1: knobs off == main
if on 1; then
mkdir -p "$O/g1b"; "$BASE" toks 50 4 1 "$O/g1b" 64 $A lr=3e-4 warmup=10 cool=0.2 zinit=1 > "$O/g1b.log" 2>&1 || fail g1 base
t g1n 50 lr=3e-4 warmup=10 cool=0.2 zinit=1
cmp "$O/g1b/params.f32" "$O/g1n/params.f32" || fail g1 "knobs off: params after 50 updates differ from main's binary"
echo "PASS G1 off == main: 50 updates, params.f32 $(stat -c %s "$O/g1n/params.f32") B byte-equal"
rm -f "$O"/g1*/params.f32
fi

# G2: B = 0 start
S="init=$START lr=1e-4 warmup=0"
if on 2; then
t g2p 1 $S zdump="$O/z.plain.f32"
t g2l 1 $S xr=64 frz=1 zdump="$O/z.lora.f32"
t g2r 1 $S xr=64 xe=1 xnull=1 frz=1 zdump="$O/z.routed.f32"
$ZC "$O/z.plain.f32" "$O/z.lora.f32" "$V" | tee "$O/g2l.txt"
$ZC "$O/z.plain.f32" "$O/z.routed.f32" "$V" | tee "$O/g2r.txt"
rm -f "$O"/z.*.f32 "$O"/g2*/params.f32
echo "PASS G2 B = 0: step-0 logits byte-equal (plain LoRA, routed)"
fi

# G3: gradient oracle
if on 3; then
X="init=$START lr=1e-4 warmup=0 exact=1 xbstd=0.02 frz=1"
t g3r 1 $X xr=16 xe=2 xnull=1 xtopk=${XTK:-0} xkd=0.5 xfd=2:1e-2
t g3p 1 $X xr=16 xt=w1,w3,w2,wo xfd=2:1e-2
for n in g3r g3p; do
  grep '^XFD worst' "$O/$n.log" | awk -v tol="$FDTOL" '{exit !($5 + 0 <= tol && $9 + 0 == 0)}' || fail g3 "$n: $(grep '^XFD worst' "$O/$n.log")"
done
t g3m 1 $X xr=16 xe=2 xnull=1 xtopk=${XTK:-0} xfd=0:1e-2 gmut=x2
grep '^XFD worst' "$O/g3m.log" | awk -v tol="$FDTOL" '{exit !($5 + 0 > tol)}' || fail g3 "planted x2 passed the oracle"
echo "PASS G3a oracle: per-block central difference == the backward (worst $(awk '/^XFD worst/{print $5}' "$O/g3r.log") routed+KL, $(awk '/^XFD worst/{print $5}' "$O/g3p.log") plain+wo); x2 rejected"
rm -f "$O"/g3*/params.f32
fi
if on 6; then
R="init=$START lr=1e-4 warmup=0 xbstd=0.02 frz=1 xr=16 xe=2 xnull=1 xtopk=${XTK6:-0} xkd=0.5"  # full softmax: top-k selection differs between builds on near-tie rows (top-2 reads 0.069 on the L4 router)
t g3e 1 $R exact=1 xgdump="$O/xg.exact.f32"
t g3b 1 $R xgref="$O/xg.exact.f32"
t g3x 1 $R xgref="$O/xg.exact.f32" gmut=x2
grep '^XGREF worst' "$O/g3b.log" | awk -v tol="$BFTOL" '{exit !($3 + 0 <= tol && $5 + 0 == 0)}' || fail g3 "bf16 vs exact: $(grep '^XGREF worst' "$O/g3b.log")"
grep '^XGREF worst' "$O/g3x.log" | awk -v tol="$BFTOL" '{exit !($3 + 0 > tol)}' || fail g3 "planted x2 passed bf16 vs exact"
echo "PASS G3b bf16 expert gradient vs exact per block: worst $(awk '/^XGREF worst/{print $3}' "$O/g3b.log") (tol $BFTOL); x2 rejected"
rm -f "$O"/g3*/params.f32
fi

# G4: frozen base, same seed, routing log
if on 4; then
t g4a 20 $S xr=64 frz=1
t g4b 20 $S xr=64 frz=1
[ "$(sha256sum < "$START")" = "$(sha256sum < "$O/g4a/params.f32")" ] || fail g4 "frozen base changed (params.f32 sha)"
grep -q '^FRZ base gradient nonzero 0 ' "$O/g4a.log" || fail g4 "no FRZ PASS line"
for d in g4a g4b; do .work/ckpt extract "$O/$d/experts.gguf" "$O/$d/xx" > /dev/null; done
cmp "$O/g4a/xx/experts.bin" "$O/g4b/xx/experts.bin" || fail g4 "two same-seed runs: experts differ"
t g4r 20 $S xr=64 xe=2 xnull=1 frz=1
grep -q '^ROUTE it' "$O/g4r.log" || fail g4 "routed run has no ROUTE lines"
echo "PASS G4 frozen base: params sha unchanged, no base gradient, same-seed experts byte-equal, routes logged"
rm -f "$O"/g4*/params.f32
fi

# G5: merge (router-free) and its refusal (routed); XFROM = experts of a G4 run (default this OUT's)
if on 5; then
XF=${XFROM:-$O/g4a/experts.gguf}
t g5e 1 init="$START" lr=0 warmup=0 exact=1 xr=64 frz=1 xinit="$XF" zdump="$O/z.x.f32" xmerge="$O/merged.f32"
t g5m 1 init="$O/merged.f32" lr=0 warmup=0 exact=1 zdump="$O/z.m.f32"
$ZC "$O/z.x.f32" "$O/z.m.f32" "$V" "$MTOL" | tee "$O/g5.txt"
if "$BIN" toks 1 4 1 "$O/g5r" 64 $A init="$START" lr=0 xr=64 xe=1 xnull=1 frz=1 xmerge="$O/bad.f32" > "$O/g5r.log" 2>&1; then fail g5 "a routed merge was accepted"; fi
grep -q 'FAIL merge: a routed expert' "$O/g5r.log" || fail g5 "routed merge refused for another reason: $(tail -1 "$O/g5r.log")"
# K6a: one more always-on expert next to the loaded one (B = 0: same logits), then train it with the old one held
t g5k 1 init="$START" lr=0 warmup=0 exact=1 xr=64 xe=2 xrt=0 frz=1 xinit="$XF" zdump="$O/z.k.f32"
$ZC "$O/z.x.f32" "$O/z.k.f32" "$V" | tee "$O/g5k.txt"
t g5t 5 $S xr=64 xe=2 xrt=0 frz=1 xinit="$XF" xtrain=1
grep -q '^XTRAIN held .* PASS' "$O/g5t.log" || fail g5 "xtrain: $(grep '^XTRAIN' "$O/g5t.log")"
rm -f "$O"/z.*.f32 "$O"/g5*/params.f32
echo "PASS G5 merge: exact forward with experts vs folded params within $MTOL; routed merge refused; added expert keeps the logits, held expert unchanged"
fi
echo "PASS xpert-gate (sections $ONLY)"
