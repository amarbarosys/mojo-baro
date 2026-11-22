#!/usr/bin/env bash
# metis-train: the standard Metis training run, interruptible at any point and resumable at any point.
#   metis-train.sh RUN_DIR CORPUS.u16 [STEPS]      (STEPS 2400)
#   LOOP=K: run K chunks in one gpu-wait job (the script re-runs itself inside the job with INJOB=1).
#   CHUNK=K: stop after K more updates (stopat=, writes the checkpoint); call again to run the next chunk. SAVE defaults
#   to K then. SEQ may change between chunks (resume checks np and steps only); BIN follows SEQ (q512r, q2048r, q4096r:
#   same -D line with LAT_S=SEQ, built with -I miniagi/latent -I miniagi/train). STEADY 2026-11-20: 4096 169.4 ms,
#   2048 142.2, 512 123.5 per 16,384-id update (.work/metis-opt/seq2).
# First call trains from zero; every later call with the same RUN_DIR continues from RUN_DIR/ckpt.gguf (saved every SAVE
# updates, atomically), byte-identical to an uninterrupted run (miniagi/latent/resume-gate.sh). Stop it any time with
# `gpu-wait cancel JOB` (or Ctrl-C); at most SAVE updates are lost (SAVE 200 = ~34 s at S=4096 b=4).
# Recipe = the best measured on this trainer (~/Brain/LocalTraining/methods-63m.md): AdamW lr 3e-4, warmup 30, WSD cool
# 0.2, zinit=1 (WIN -0.053 bpb); QK-norm on (the qwen3 export needs it); Muon family closed (LOSS). Env overrides:
# BIN (.work/latent63m/q4096r: run.mojo with save/resume, -D LAT_S=4096 LAT_QKN=1 LAT_D=1024 LAT_H=16 LAT_L=5 LAT_FF=2816
# LAT_V=8192 LAT_EC=2048 LAT_OPT=7864319), SEQ (4096), B (16384 / SEQ), SAVE (200), VOCAB (.work/tokq/q.vocab), TIMEOUT (7200 s),
# SHARED=1 VRAM=13: co-run beside other --shared jobs (S2048 b8 peaks at 11.7 GB; an exclusive 22 GB job starves on a
# busy card). LR (3e-4), WARMUP (30), SEED (1), XARGS (more k=v trainer args, e.g. init=PARAMS.f32 ecorp=MIX.u16 emix=0.3 emixall=1).
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
cd "$(dirname "$0")/../.."
D=${1:?RUN_DIR}; C=${2:?CORPUS.u16}; N=${3:-2400}
SEQ=${SEQ:-4096}; BIN=${BIN:-.work/latent63m/q${SEQ}r}; B=${B:-$((16384 / SEQ))}; CHUNK=${CHUNK:-0}
SAVE=${SAVE:-$([ "$CHUNK" -gt 0 ] && echo "$CHUNK" || echo 200)}  # one save per chunk: a save costs ~1.9 s
VOCAB=${VOCAB:-.work/tokq/q.vocab}; TIMEOUT=${TIMEOUT:-7200}; LR=${LR:-3e-4}; WARMUP=${WARMUP:-30}; SEED=${SEED:-1}; XARGS=${XARGS:-}
# Experts (miniagi/latent/lora.mojo, sleep consolidation), all off by default (the args line is then unchanged):
#   XR rank (0 off), XE experts per layer (1), XNULL=1 router option "base path", XTOPK (0: all options), XRT router on/off
#   (-1: on when XE > 1 or XNULL; XRT=0 with XE > 1 = every expert always on, foldable), XT targets (w1,w3,w2;
#   add wo for the attention output), XALPHA (0: = XR, scale 1), XLR expert lr (-1: LR), XKD KL weight to the frozen start model,
#   XINIT experts file (an earlier m/experts.gguf; fewer experts fill the first slots), XTRAIN K holds experts [0, K) fixed,
#   FREEZE=1 frozen base (no base gradient or Adam state), XMERGE=1 also writes m/merged.f32 (router-free experts folded in).
if [ "${XR:-0}" -gt 0 ]; then
  XARGS="$XARGS xr=$XR xe=${XE:-1} xnull=${XNULL:-0} xtopk=${XTOPK:-0} xrt=${XRT:--1} xt=${XT:-w1,w3,w2} xalpha=${XALPHA:-0} xlr=${XLR:--1} xkd=${XKD:-0} xtrain=${XTRAIN:-0}${XINIT:+ xinit=$XINIT}"
  [ "${FREEZE:-0}" = 1 ] && XARGS="$XARGS frz=1"
  [ "${XMERGE:-0}" = 1 ] && XARGS="$XARGS xmerge=$D/m/merged.f32"
fi
[ -x "$BIN" ] && [ -s "$C" ] && [ -s "$VOCAB" ] || fail input "need BIN $BIN, corpus $C, vocab $VOCAB"
[ -x .work/ckpt ] || ./.venv/bin/mojo build miniagi/latent/ckpt.mojo -I miniagi/latent -o .work/ckpt > /dev/null || fail build ckpt
mkdir -p "$D/m"
LOOP=${LOOP:-1}  # LOOP=K: K chunks back to back inside ONE gpu-wait job (no queue wait between chunks)
if [ "${INJOB:-0}" = 0 ]; then
  gpu-wait run ${PRIO:+--priority "$PRIO"} ${SHARED:+--shared} --vram "${VRAM:-22}" --mem 16 --timeout "$TIMEOUT" -- env INJOB=1 SEQ="$SEQ" BIN="$BIN" B="$B" CHUNK="$CHUNK" SAVE="$SAVE" \
    VOCAB="$VOCAB" LOOP="$LOOP" LR="$LR" WARMUP="$WARMUP" SEED="$SEED" XARGS="$XARGS" bash "$PWD/miniagi/latent/metis-train.sh" "$D" "$C" "$N" \
    || fail train "see $D/train.log (rerun the same command to resume from the last save)"
  grep -E '^(params|RESUME|STEADY|RESULT|CKPT)' "$D/train.log" | tail -4
  exit 0
fi
for i in $(seq "$LOOP"); do
  R=""; s=0
  if [ -s "$D/ckpt.gguf" ]; then
    rm -rf "$D/resume"; .work/ckpt extract "$D/ckpt.gguf" "$D/resume" > /dev/null || fail extract "$D/ckpt.gguf"
    s=$(awk -F'\t' '$1 == "baro.meta.step" {print $2}' "$D/resume/meta.txt")
    [ "$s" -lt "$N" ] || { echo "DONE already: $D/ckpt.gguf is at step $s of $N"; exit 0; }
    R="resume=$D/resume"; echo "chunk $i/$LOOP: resume $D at step $s of $N $(date +%T)"
  else
    echo "chunk $i/$LOOP: fresh run $D, $N steps $(date +%T)"
  fi
  ARGS="toks $N $B $SEED $D/m 256 corpus=$C vocab=$VOCAB seq=$SEQ lr=$LR warmup=$WARMUP cool=0.2 zinit=1 warm=20 ckpt=$D/ckpt.gguf save=$SAVE $XARGS $R"
  [ "$CHUNK" -gt 0 ] && [ $((s + CHUNK)) -lt "$N" ] && ARGS="$ARGS stopat=$((s + CHUNK))"
  echo "$ARGS" > "$D/args.txt"
  $BIN $ARGS >> "$D/train.log" 2>&1 || fail train "chunk $i, see $D/train.log"
done
echo "chunks done $(date +%T)"
