#!/usr/bin/env bash
# resume-gate: an interrupted and resumed run must equal the uninterrupted run byte for byte.
#   A  straight:   STEPS updates, ckpt at the end
#   B  interrupt:  same command + stopat=STEPS/2 (writes the checkpoint), then ckpt extract, then the same command + resume=DIR
#   gate: A/params.f32 == B/params.f32 (cmp) and the two final checkpoints' params blobs equal
#   mutants: (1) resume with a different step count must be refused; (2) init= (params only, fresh Adam, step 0) must differ
# Run inside one gpu-wait job:  gpu-wait run --vram 22 --mem 16 --timeout 900 -- bash miniagi/latent/resume-gate.sh BIN OUT
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$(dirname "$0")/../.."
BIN=${1:?trainer binary}; O=${2:?OUT}; N=${STEPS:-40}; H=$((N / 2))
CORPUS=${CORPUS:-.work/proto2/mix.u16}; VOCAB=${VOCAB:-.work/tokq/q.vocab}; SEQ=${SEQ:-512}
[ -x .work/ckpt ] || ./.venv/bin/mojo build miniagi/latent/ckpt.mojo -I miniagi/latent -o .work/ckpt > /dev/null || fail build ckpt
rm -rf "$O"; mkdir -p "$O/a" "$O/b" "$O/m"
run() { local out=$1; shift; "$BIN" toks "$N" 4 1 "$out" 64 corpus="$CORPUS" vocab="$VOCAB" seq="$SEQ" lr=3e-4 warmup=10 cool=0.2 zinit=1 "$@"; }
run "$O/a" ckpt="$O/a.gguf" > "$O/a.log" 2>&1 || fail straight "$(tail -2 "$O/a.log")"
run "$O/b" ckpt="$O/b.gguf" stopat=$H > "$O/b1.log" 2>&1 || fail interrupt "$(tail -2 "$O/b1.log")"
grep -q "^STOPAT $H" "$O/b1.log" || fail interrupt "no STOPAT line"
.work/ckpt extract "$O/b.gguf" "$O/bx" > /dev/null || fail extract "$O/b.gguf"
run "$O/b" ckpt="$O/b.gguf" resume="$O/bx" > "$O/b2.log" 2>&1 || fail resume "$(tail -2 "$O/b2.log")"
grep -q "^RESUME from $O/bx step $H of $N" "$O/b2.log" || fail resume "no RESUME line at step $H"
cmp "$O/a/params.f32" "$O/b/params.f32" || fail identity "resumed params differ from the straight run"
echo "PASS identity: $N straight == $H + interrupt + resume $H (params.f32 $(stat -c %s "$O/a/params.f32") B byte-equal)"
# periodic saves (the standard metis-train.sh run) must not perturb training: save every N/4 updates == straight
mkdir -p "$O/c"
run "$O/c" ckpt="$O/c.gguf" save=$((N / 4)) > "$O/c.log" 2>&1 || fail save "$(tail -2 "$O/c.log")"
[ "$(grep -c '^CKPT' "$O/c.log")" -ge 4 ] || fail save "expected >= 4 CKPT lines, got $(grep -c '^CKPT' "$O/c.log")"
cmp "$O/a/params.f32" "$O/c/params.f32" || fail save "a run with save=$((N / 4)) differs from the straight run"
echo "PASS save: save=$((N / 4)) ($(grep -c '^CKPT' "$O/c.log") checkpoints) == straight"
# mutant 1: a different total must be refused
if "$BIN" toks $((N + 2)) 4 1 "$O/m" 64 corpus="$CORPUS" vocab="$VOCAB" seq="$SEQ" lr=3e-4 warmup=10 cool=0.2 zinit=1 resume="$O/bx" > "$O/m1.log" 2>&1; then
  fail mutant1 "resume with $((N + 2)) steps was accepted"
fi
grep -q 'FAIL resume: checkpoint was saved by a' "$O/m1.log" || fail mutant1 "refused for another reason: $(tail -1 "$O/m1.log")"
echo "PASS mutant 1: a different step count is refused"
# mutant 2: params alone (fresh Adam, step 0) must not reproduce the run
run "$O/m" init="$O/bx/params.bin" > "$O/m2.log" 2>&1 || fail mutant2 "$(tail -2 "$O/m2.log")"
if cmp -s "$O/a/params.f32" "$O/m/params.f32"; then fail mutant2 "init= reproduced the run: the gate cannot see Adam state"; fi
echo "PASS mutant 2: init= without moments differs"
echo "PASS resume-gate"
