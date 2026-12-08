#!/usr/bin/env bash
# metis-sleep: GPU steps of the Metis sleep round (prereg docs/plans/2026-11-21-metis-sleep-prereg.md).
#   metis-sleep.sh train DIR INIT.f32 EPIS.u16 SEED [STEPS]  continued fine-tune: S2048, lr 1e-4 constant, cool 0.2, no warmup,
#                                                            rehearsal = .work/mx/mx.u16 windows, EPIS = 30% of the sequences
#                                                            (emixall: 2,3,2,3,2 of 8 per update); STEPS 600
#   metis-sleep.sh export PARAMS.f32 OUT.gguf                 superbpe exporter of the x4096 round, metis.jinja
#   metis-sleep.sh bpb PARAMS.f32 OUT_DIR                     test_bpb as the x4096 RESULT line (mx.u16 last 0.5%, S4096,
#                                                            256 windows, stream 20001): one update at lr 0
#   metis-sleep.sh toolgate MODEL.gguf OUT_DIR [dev]          metis-toolgate.sh 30/20/10 (56 rows) or the 16-row dev split,
#                                                            llama-server F32 on the GPU, 16K context
# Each GPU step runs under gpu-wait with a timeout, env inside the job.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
cd "$(dirname "$0")/../.."
R=$PWD; X=.work/mx

case "${1:?train | export | bpb | toolgate}" in
train)
  D=${2:?DIR} I=${3:?INIT.f32} E=${4:?EPIS.u16} S=${5:?SEED} N=${6:-600}
  [ -s "$I" ] && [ -s "$E" ] || fail input "$I / $E"
  PRIO=80 SHARED=1 VRAM=13 SEQ=2048 BIN=$R/.work/sleep/bin/${SLEEPBIN:-q2048s} VOCAB=$X/q.vocab LR=${SLR:-1e-4} WARMUP=0 SEED=$S SAVE=$N TIMEOUT=900 \
    XARGS="init=$I ecorp=$E emix=${EMIX:-0.3} emixall=1" miniagi/latent/metis-train.sh "$D" $X/mx.u16 "$N"
  [ -s "$D/m/params.f32" ] || fail train "no $D/m/params.f32"
  rm -rf "$D/ckpt.gguf" "$D/resume"  # one chunk per arm: the 832 MB checkpoint is not resumed (disk cap 4 GB)
  grep -E '^(STEADY|RESULT)' "$D/train.log" | tail -2 ;;
export)
  P=${2:?PARAMS.f32} O=${3:?OUT.gguf}
  $X/gguf_qwen3_x "$P" $X/tok/tokenizer.json ~/Models/qwen3-8b/tokenizer_config.json "$(basename "${O%.gguf}")" "$O" \
    miniagi/latent/metis.jinja > "${O%.gguf}.export.log" 2>&1 || fail export "see ${O%.gguf}.export.log"
  [ "$(grep -a -c superbpe "$O")" -ge 1 ] || fail pretype "no superbpe in $O"
  echo "export $O" ;;
bpb)
  P=${2:?PARAMS.f32} O=${3:?OUT_DIR}; mkdir -p "$O/m"
  B=$R/.work/lanes/metis-kern/.work/mk/bin/q4096k1
  # q4096k1 eval-only runs fault or return NaN rarely (1 fault + 2 NaN in 190, fix lane w0X:pA): until fixed every
  # eval runs twice in one job and counts only when both are finite and bit-equal; a second call on a dir that has
  # bpb.log verifies that result (bpb2.log) before it is trusted
  local_runs="1 2"; [ -s "$O/bpb.log" ] && local_runs=2
  for k in $local_runs; do
    lg=$O/bpb.log; [ "$k" = 2 ] && lg=$O/bpb2.log
    gpu-wait run --priority 80 --vram 16 --mem 4 --timeout 600 -- bash -c "cd $R && $B toks 1 4 1 $O/m 256 corpus=$X/mx.u16 vocab=$X/q.vocab \
      seq=4096 lr=0 warmup=0 init=$P > $lg 2>&1" || fail bpb "see $lg"
    rm -f "$O/m/params.f32"  # an lr 0 copy of the input (disk: 277 MB)
  done
  b1=$(awk '/^RESULT/ {print $4}' "$O/bpb.log"); b2=$(awk '/^RESULT/ {print $4}' "$O/bpb2.log")
  [[ "$b1" =~ ^[0-9]+\.[0-9]+$ ]] && [[ "$b2" =~ ^[0-9]+\.[0-9]+$ ]] || fail bpb "not finite: '$b1' / '$b2' ($O)"
  [ "$b1" = "$b2" ] || fail bpb "two evals differ: $b1 vs $b2 ($O)"
  echo "test_bpb $b1" | tee "$O/bpb.txt" ;;
toolgate)
  M=${2:?MODEL.gguf} O=${3:?OUT_DIR}; mkdir -p "$O"
  if [ "${4:-}" = dev ]; then hd=.work/sleep/w/dev; ns=(7 6 3); else hd=.work/tooldata; ns=(30 20 10); fi
  # one gpu-wait job per kind (js, brain, web): each stays near the shared XTX's 300 s; the same rows as one 30/20/10 run
  : > "$O/score.jsonl"; : > "$O/summary.txt"
  for k in 0 1 2; do
    a=(0 0 0); a[$k]=${ns[$k]}; mkdir -p "$O/k$k"
    gpu-wait run --shared --vram 2 --mem 4 --timeout 600 -- bash -c "cd $R && env CTX=16384 MAXTOK=16000 PORT=${PORT:-8795} \
      miniagi/latent/metis-toolgate.sh $M $hd $O/k$k ${a[*]} 0 > $O/k$k/gate.log 2>&1" || fail toolgate "see $O/k$k/gate.log"
    grep -q "^metis-chat model $M " "$O/k$k/gate.log" || fail receipt "$O/k$k/gate.log names no served model $M (port collision guard)"
    cat "$O/k$k/score.jsonl" >> "$O/score.jsonl"; head -1 "$O/k$k/summary.txt" >> "$O/summary.txt"
  done
  jq -s '{used: (map(select(.used)) | length), n: length, max_per_msg: (map(.maxmsg) | max)}' -c "$O/score.jsonl" | tee "$O/gate.txt" ;;
toolgate-cpu)  # the same rows on CPU F32 (start dev: per-row identical to the GPU run), for a starved GPU queue
  M=${2:?MODEL.gguf} O=${3:?OUT_DIR}; mkdir -p "$O"
  if [ "${4:-}" = dev ]; then hd=.work/sleep/w/dev; ns="7 6 3 0"; else hd=.work/tooldata; ns="30 20 10 0"; fi
  env NGL=0 Q8=0 CTX=16384 MAXTOK=16000 PORT=${PORT:-8761} miniagi/latent/metis-toolgate.sh "$M" $hd "$O" $ns > "$O/gate.log" 2>&1 || fail toolgate "see $O/gate.log"
  grep -q "^metis-chat model $M " "$O/gate.log" || fail receipt "$O/gate.log names no served model $M"
  jq -s '{used: (map(select(.used)) | length), n: length, max_per_msg: (map(.maxmsg) | max)}' -c "$O/score.jsonl" | tee "$O/gate.txt" ;;
*) fail cmd "$1" ;;
esac
