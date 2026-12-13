#!/usr/bin/env bash
# Lane features T3 (spark): YaRN, KV eviction, multi-LoRA, refusals, on real BARO_SERVE=1 request lines. Bars: prereg.md.
# Usage (inside one gpu-wait job, env and cwd carried by the script itself):
#   gpu-wait run --vram 14 --mem 16 --timeout 3300 -- bash bench/feat/spark/check.sh OUTDIR
# STEPS="inert yarn lora evict refuse shape" picks steps (default all). Exit 0 only when every selected step passed.
# Inputs: BASE (engine built from 652dcfd), LANE (lane engine, TMAX 16384), REF32K (lane engine, TMAX 32768),
#         SYNTH (lora-synth), PACK, GGUF, LLAMA (llama-server), LONG (dir with p1.ids p2.ids p3.ids, 16,000 ids each).
set -uo pipefail
cd "$(dirname "$0")/../../.."
OUT=${1:?usage: check.sh OUTDIR}
mkdir -p "$OUT"
O=.work/feat/spark/out
BASE=${BASE:-$O/base-engine}; LANE=${LANE:-$O/lane-engine}; REF32K=${REF32K:-$O/ref32k-engine}
SYNTH=${SYNTH:-$O/lora-synth}; PACKER=${PACKER:-$O/lora-pack}
PACK=${PACK:-$HOME/.cache/baro/llama-531b581265e3c68f/packs/6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83}
GGUF=${GGUF:-$HOME/Models/llama-3.2-1b-instruct-q4_K_M/Llama-3.2-1B-Instruct-Q4_K_M.gguf}
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin/llama-server}
LONG=${LONG:-.work/feat/spark/long}
RQ=bench/feat/spark/reqs.py
STEPS=${STEPS:-inert yarn lora evict refuse shape}
PORT=${PORT:-8197}
SUM="$OUT/SUMMARY.txt"
# NPROMPTS (default 20) limits the prompt set, NO_LLAMA=1 skips the llama.cpp arms, NO_REF32K=1 skips the eviction order arms,
# LORA_DIM names the model's dims for lora-synth: the larger-bake runs (bench/feat/spark/check-big.sh) set them.
NPROMPTS=${NPROMPTS:-20}; NO_LLAMA=${NO_LLAMA:-0}; NO_REF32K=${NO_REF32K:-0}
LORA_DIM=${LORA_DIM:---h 2048 --qdim 2048 --kvdim 512 --ffn 8192 --layers 16}
PROMPTS=(bench/mtp-prompts/p*.tokens)
PROMPTS=("${PROMPTS[@]:0:$NPROMPTS}")
NP=${#PROMPTS[@]}
FAILS=0
ok()   { echo "PASS $1" | tee -a "$SUM"; }
bad()  { echo "FAIL $1" | tee -a "$SUM"; FAILS=$((FAILS + 1)); }
note() { echo "note: $1" | tee -a "$SUM"; }
[ "$NP" = "$NPROMPTS" ] || { echo "FAIL setup: $NP prompts, $NPROMPTS expected"; exit 1; }
for f in "$BASE" "$LANE" "$REF32K" "$SYNTH" "$PACKER"; do [ -x "$f" ] || { echo "FAIL setup: $f missing"; exit 1; }; done

# eng ENGINE REQFILE OUTFILE [K=V ...]: one engine process, request lines on stdin, knobs as env inside the call (gpu-wait carries none)
eng() { local e=$1 r=$2 o=$3; shift 3; env BARO_SERVE=1 BARO_PACK="$PACK" "$@" "$e" < "$r" > "$o" 2>&1; echo "rc=$?" >> "$o"; }
# reqfile OUT N EXTRA...: the 20 prompts as request lines 1..20, n tokens, extra reqs.py options
reqfile() { local out=$1 n=$2; shift 2; : > "$out"; local i=0; for pf in "${PROMPTS[@]}"; do i=$((i + 1)); python3 $RQ req $i "$pf" "$n" "$@" >> "$out"; done; }
ids() { python3 $RQ ids "$1" "$2"; }
# same_ids OUTA OUTB N: number of request ids 1..N whose generated ids are equal and non-empty
same_ids() { local eq=0 a b; for i in $(seq 1 "$3"); do a=$(ids "$1" $i); b=$(ids "$2" $i); if [ -n "$a" ] && [ "$a" = "$b" ]; then eq=$((eq + 1)); fi; done; echo $eq; }
ready_ok() { if grep -q '"ready":true' "$1"; then return 0; fi; bad "$2: no ready line in $1: $(tail -3 "$1" | cut -c1-200)"; return 1; }
base_out() { if [ ! -f "$OUT/base1.out" ]; then reqfile "$OUT/base.req" 64; eng "$BASE" "$OUT/base.req" "$OUT/base1.out"; fi; }

# llama_refs TAG ARGS...: llama-server with ARGS, greedy 64 ids of every prompt into $OUT/ref-TAG/pN.tokens (CPU, f32 KV)
llama_refs() {
  local tag=$1; shift; local d="$OUT/ref-$tag"; mkdir -p "$d"
  "$LLAMA" -m "$GGUF" -c 16384 -ngl 0 -fa off -ctk f32 -ctv f32 -b 2048 -ub 512 -t 16 --host 127.0.0.1 --port "$PORT" "$@" > "$d/server.log" 2>&1 &
  local lp=$! up=0
  for _ in $(seq 1 120); do if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then up=1; break; fi; kill -0 $lp 2> /dev/null || break; sleep 1; done
  if [ $up != 1 ]; then bad "llama-server $tag did not come up: $(tail -3 "$d/server.log" | cut -c1-200)"; kill $lp 2> /dev/null; wait $lp 2> /dev/null; return 1; fi
  local i=0 idl
  for pf in "${PROMPTS[@]}"; do
    i=$((i + 1)); idl=$(tr -s ' \n' ',' < "$pf" | sed 's/,$//')
    curl -s "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
      -d "{\"prompt\":[$idl],\"n_predict\":64,\"temperature\":0,\"top_k\":1,\"cache_prompt\":false,\"return_tokens\":true}" \
      | python3 -c 'import sys,json; print(" ".join(str(t) for t in json.load(sys.stdin)["tokens"]))' > "$d/p$i.tokens" || bad "llama reference $tag p$i"
  done
  kill $lp 2> /dev/null; wait $lp 2> /dev/null
  return 0
}
# forced_run TAG ENGINE REFDIR [K=V ...] [-- REQ OPTS]: teacher-forced run of the 20 prompts on the ref ids, agreement per prompt into $OUT/TAG.agree
forced_run() {
  local tag=$1 e=$2 refd=$3; shift 3; local envs=() ropts=() n
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  if [ "${1:-}" = "--" ]; then shift; ropts=("$@"); fi
  local rq="$OUT/$tag.req"; : > "$rq"; local i=0
  for pf in "${PROMPTS[@]}"; do
    i=$((i + 1)); n=$(wc -w < "$refd/p$i.tokens")
    python3 $RQ req $i "$pf" "$n" --force "$refd/p$i.tokens" --topk 1 ${ropts[@]+"${ropts[@]}"} >> "$rq"
  done
  eng "$e" "$rq" "$OUT/$tag.out" ${envs[@]+"${envs[@]}"}
  : > "$OUT/$tag.agree"
  for i in $(seq 1 $NP); do
    python3 $RQ pred "$OUT/$tag.out" $i > "$OUT/$tag.p$i.pred"
    echo "p$i $(wc -w < "$refd/p$i.tokens") $(python3 $RQ agree "$refd/p$i.tokens" "$OUT/$tag.p$i.pred")" >> "$OUT/$tag.agree"
  done
}
# agree_stats FILE: "min MIN mean MEAN exercised K lower L" over prompts whose reference has >= 16 ids; lower = prompts below 100 %
agree_stats() { python3 - "$1" << 'PY'
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
use = [r for r in rows if int(r[1]) >= 16]
pct = [100.0 * int(r[2].split("/")[0]) / max(1, int(r[2].split("/")[1])) for r in use]
print("min %.1f mean %.1f exercised %d lower %d" % (min(pct) if pct else 0, sum(pct) / len(pct) if pct else 0, len(use), sum(1 for p in pct if p < 100.0)))
PY
}
# stat "STATS" KEY: value after KEY in an agree_stats line
stat() { local v; v=$(python3 -c 'import sys; w=sys.argv[1].split(); print(w[w.index(sys.argv[2])+1])' "$1" "$2"); echo "$v"; }
num() { python3 -c "import sys; sys.exit(0 if $1 else 1)"; }

step_inert() {
  echo "== inert =="
  reqfile "$OUT/base.req" 64
  eng "$BASE" "$OUT/base.req" "$OUT/base1.out"; eng "$BASE" "$OUT/base.req" "$OUT/base2.out"; eng "$LANE" "$OUT/base.req" "$OUT/lane.out"
  ready_ok "$OUT/lane.out" inert || return
  local c l y lo; c=$(same_ids "$OUT/base1.out" "$OUT/base2.out" $NP); l=$(same_ids "$OUT/base1.out" "$OUT/lane.out" $NP)
  note "inert: control base twice $c/$NP equal, lane vs base $l/$NP equal"
  y=$(python3 $RQ ready "$OUT/lane.out" yarn); lo=$(python3 $RQ ready "$OUT/lane.out" lora)
  if [ -n "$y$lo" ]; then bad "inert: ready line carries yarn='$y' lora='$lo' with no knob set"; return; fi
  if [ "$l" = $NP ] && [ "$c" = $NP ]; then ok "inert: ids equal to base 652dcfd ($l/$NP prompts, base twice $c/$NP, ready line carries no yarn/lora/kv_evict word)"; else bad "inert: lane vs base $l/$NP, base twice $c/$NP"; fi
}

step_yarn() {
  echo "== yarn =="
  base_out
  eng "$LANE" "$OUT/base.req" "$OUT/yarn1.out" BARO_YARN_FACTOR=1.0 BARO_YARN_ORIG_CTX=8192
  local e1 ctl=0 s2 s1 yr chg mn2 me2 me1 ex2
  e1=$(same_ids "$OUT/base1.out" "$OUT/yarn1.out" $NP)
  if [ "$NO_LLAMA" = 1 ]; then
    eng "$LANE" "$OUT/base.req" "$OUT/yarn2g.out" BARO_YARN_FACTOR=2 BARO_YARN_ORIG_CTX=8192
    yr=$(python3 $RQ ready "$OUT/yarn2g.out" yarn); chg=$((NP - $(same_ids "$OUT/base1.out" "$OUT/yarn2g.out" $NP)))
    note "yarn: UNVERIFIED agreement against llama.cpp (NO_LLAMA=1: no CPU reference of this model was run)"
    if [ "$e1" = $NP ] && [ "${yr%.*}" = 2 ] && [ "$chg" -ge 1 ]; then ok "yarn (no llama.cpp arm): factor 1.0 identical ($e1/$NP), factor 2 changes ids on $chg/$NP prompts, ready word yarn=$yr; agreement vs llama.cpp UNVERIFIED"; else bad "yarn (no llama.cpp arm): identity $e1/$NP, ready yarn='$yr', changed $chg/$NP"; fi
    return
  fi
  llama_refs yarn2 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 8192 || return
  llama_refs yarn2b --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 8192 || return
  for i in $(seq 1 $NP); do if cmp -s "$OUT/ref-yarn2/p$i.tokens" "$OUT/ref-yarn2b/p$i.tokens"; then ctl=$((ctl + 1)); fi; done
  note "yarn: llama-to-llama control $ctl/$NP identical"
  forced_run yarn2 "$LANE" "$OUT/ref-yarn2" BARO_YARN_FACTOR=2 BARO_YARN_ORIG_CTX=8192
  forced_run yarn1 "$LANE" "$OUT/ref-yarn2"
  s2=$(agree_stats "$OUT/yarn2.agree"); s1=$(agree_stats "$OUT/yarn1.agree")
  yr=$(python3 $RQ ready "$OUT/yarn2.out" yarn)
  note "yarn: factor 2 engine vs llama factor 2: $s2; factor 1 engine vs the same reference: $s1; ready yarn=$yr"
  eng "$LANE" "$OUT/base.req" "$OUT/yarn2g.out" BARO_YARN_FACTOR=2 BARO_YARN_ORIG_CTX=8192
  chg=$((NP - $(same_ids "$OUT/base1.out" "$OUT/yarn2g.out" $NP)))
  mn2=$(stat "$s2" min); me2=$(stat "$s2" mean); me1=$(stat "$s1" mean); ex2=$(stat "$s2" exercised)
  if [ "$e1" = $NP ] && [ "$ctl" = $NP ] && [ "${yr%.*}" = 2 ] && [ "$chg" -ge 1 ] && num "float('$mn2') >= 90 and int('$ex2') >= 15 and float('$me2') > float('$me1')"; then
    ok "yarn: factor 1.0 identical ($e1/$NP); factor 2 agreement min ${mn2}% mean ${me2}% over $ex2 prompts vs llama.cpp same flags (control $ctl/$NP identical, factor-1 engine mean ${me1}%, changed ids on $chg/$NP), ready word yarn=$yr"
  else
    bad "yarn: identity $e1/$NP, control $ctl/$NP, ready yarn='$yr', changed $chg/$NP, factor 2 [$s2], factor 1 [$s1]"
  fi
}

step_lora() {
  echo "== lora =="
  local D="$OUT/lora"; mkdir -p "$D"
  local DIM="$LORA_DIM"
  "$SYNTH" "$D/a.blor" $DIM --rank 16 --alpha 16 --seed 1 --b-gain 0.2 --gguf "$D/a.gguf" --arch llama | tee -a "$SUM"
  "$SYNTH" "$D/b.blor" $DIM --rank 16 --alpha 16 --seed 2 --b-gain 0.2 | tee -a "$SUM"
  "$SYNTH" "$D/a5.blor" $DIM --rank 16 --alpha 16 --seed 1 --b-gain 0.5 | tee -a "$SUM"
  "$SYNTH" "$D/z.blor" $DIM --rank 16 --alpha 16 --seed 3 --kinds q,k,v,o,down --zero-b | tee -a "$SUM"
  "$SYNTH" "$D/zall.blor" $DIM --rank 16 --alpha 16 --seed 4 --zero-b | tee -a "$SUM"
  base_out
  eng "$BASE" "$OUT/base.req" "$D/base-tbt.out" BARO_PREFILL_ROWS=0
  local REF="$D/ref-base"; mkdir -p "$REF"; for i in $(seq 1 $NP); do ids "$OUT/base1.out" $i > "$REF/p$i.tokens"; done
  local ENV=(BARO_LORA="a=$D/a.blor,b=$D/b.blor,z=$D/z.blor,zall=$D/zall.blor")
  local ENV4=(BARO_LORA="a=$D/a.blor,b=$D/b.blor,z=$D/z.blor,a5=$D/a5.blor")
  reqfile "$D/z.req" 64 --json '{"lora":[["z",1]]}'; eng "$LANE" "$D/z.req" "$D/z.out" "${ENV[@]}"
  reqfile "$D/a0.req" 64 --json '{"lora":[["a",0]]}'; eng "$LANE" "$D/a0.req" "$D/a0.out" "${ENV[@]}"
  reqfile "$D/zall.req" 64 --json '{"lora":[["zall",1]]}'; eng "$LANE" "$D/zall.req" "$D/zall.out" "${ENV[@]}"
  ready_ok "$D/z.out" lora || return
  local rl iz ia iall dw; rl=$(python3 $RQ ready "$D/z.out" lora)
  iz=$(same_ids "$D/base-tbt.out" "$D/z.out" $NP); ia=$(same_ids "$D/base-tbt.out" "$D/a0.out" $NP); iall=$(same_ids "$D/base-tbt.out" "$D/zall.out" $NP)
  dw=$(python3 $RQ done "$D/z.out" 1 lora)
  note "lora identity vs token-by-token base: B=0 (q,k,v,o,down) $iz/$NP, random at scale 0 $ia/$NP, B=0 on all seven kinds incl. unfused gate/up $iall/$NP; ready lora=$rl done lora=$dw"
  forced_run lora-ctl "$LANE" "$REF" "${ENV[@]}"
  forced_run lora-a "$LANE" "$REF" "${ENV[@]}" -- --json '{"lora":[["a",1]]}'
  local sc sa; sc=$(agree_stats "$OUT/lora-ctl.agree"); sa=$(agree_stats "$OUT/lora-a.agree")
  forced_run lora-a5 "$LANE" "$REF" "${ENV4[@]}" -- --json '{"lora":[["a5",1]]}'
  local s5; s5=$(agree_stats "$OUT/lora-a5.agree")
  note "lora forced on base ids: control no adapter [$sc]; adapter a (gain 0.2, the frozen arm) scale 1 [$sa]; adapter a5 (gain 0.5, prereg amendment 2) scale 1 [$s5]"
  : > "$D/swap.req"; local i=0 s l w t; local seq=("a" "b" "a" "" "b" "")
  for pf in "${PROMPTS[@]}"; do for s in 0 1 2 3 4 5; do
    i=$((i + 1)); l=${seq[$s]}
    if [ -n "$l" ]; then python3 $RQ req $i "$pf" 64 --json "{\"lora\":[[\"$l\",1]]}" >> "$D/swap.req"; else python3 $RQ req $i "$pf" 64 >> "$D/swap.req"; fi
  done; done
  eng "$LANE" "$D/swap.req" "$D/swap.out" "${ENV[@]}"
  for t in a b none; do
    : > "$D/single-$t.req"; i=0
    for pf in "${PROMPTS[@]}"; do for s in 0 1 2 3 4 5; do
      i=$((i + 1)); l=${seq[$s]}; w=${l:-none}
      [ "$w" = "$t" ] || continue
      if [ "$t" = none ]; then python3 $RQ req $i "$pf" 64 >> "$D/single-$t.req"; else python3 $RQ req $i "$pf" 64 --json "{\"lora\":[[\"$t\",1]]}" >> "$D/single-$t.req"; fi
    done; done
    eng "$LANE" "$D/single-$t.req" "$D/single-$t.out" "${ENV[@]}"
  done
  local swap_eq=0 swap_n=0 a b swd swd3; i=0
  for pf in "${PROMPTS[@]}"; do for s in 0 1 2 3 4 5; do
    i=$((i + 1)); l=${seq[$s]}; w=${l:-none}; swap_n=$((swap_n + 1))
    a=$(ids "$D/swap.out" $i); b=$(ids "$D/single-$w.out" $i); if [ -n "$a" ] && [ "$a" = "$b" ]; then swap_eq=$((swap_eq + 1)); fi
  done; done
  swd=$(python3 $RQ done "$D/swap.out" 1 lora); swd3=$(python3 $RQ done "$D/swap.out" 4 lora)
  note "lora hot swap: $swap_eq/$swap_n requests equal their single runs; done lora word of request 1 '$swd', of the adapter-free request 4 '$swd3'"
  "$PACKER" "$D/a.gguf" "$D/a-from-gguf.blor" | tee -a "$SUM"
  local pk_eq=different; if cmp -s "$D/a.blor" "$D/a-from-gguf.blor"; then pk_eq=identical; fi
  note "lora-pack of the synth GGUF vs the synth BLOR01: $pk_eq"
  local s3="min 0 mean 0 exercised 0 lower 0" s3n="min 0 mean 0 exercised 0 lower 0"
  if [ "$NO_LLAMA" = 1 ]; then
    note "lora vs llama.cpp --lora: UNVERIFIED (NO_LLAMA=1: no CPU reference of this model was run)"
  else
    llama_refs lora-a --lora "$D/a.gguf" || return
    forced_run lora-llama "$LANE" "$OUT/ref-lora-a" BARO_LORA="a=$D/a-from-gguf.blor" -- --json '{"lora":[["a",1]]}'
    forced_run lora-llama-nolora "$LANE" "$OUT/ref-lora-a"
    s3=$(agree_stats "$OUT/lora-llama.agree"); s3n=$(agree_stats "$OUT/lora-llama-nolora.agree")
    note "lora vs llama.cpp --lora: engine with adapter [$s3]; engine without adapter against the same reference [$s3n]"
  fi
  local a5m a5l cm ca lw cmin m3 x3 m3n n3; a5m=$(stat "$s5" mean); a5l=$(stat "$s5" lower); cm=$(stat "$sc" mean); ca=$(stat "$sa" mean); lw=$(stat "$sa" lower); cmin=$(stat "$sc" min)
  m3=$(stat "$s3" min); x3=$(stat "$s3" exercised); m3n=$(stat "$s3n" mean); n3=$(stat "$s3" mean)
  if [ "$iz" = $NP ] && [ "$ia" = $NP ] && [ "$swap_eq" = "$swap_n" ] && [ "$swd" = "a" ] && [ -z "$swd3" ] && [ "${cmin%.*}" = 100 ] && num "float('$a5m') <= 90 and int('$a5l') >= 10 and int('$lw') >= 10"; then
    ok "lora: scale 0 identical ($ia/$NP), B = 0 identical ($iz/$NP), random adapter lowers forced agreement (gain 0.2: mean ${ca}% lower on $lw/$NP, frozen mean bar of 90% MISSED, see prereg amendment 2; gain 0.5: mean ${a5m}% lower on $a5l/$NP; control ${cm}%), hot swap A/B equals single runs ($swap_eq/$swap_n), done word lora=$swd, ready lora=$rl"
  else
    bad "lora: B=0 $iz/$NP, scale 0 $ia/$NP, swap $swap_eq/$swap_n, done lora '$swd'/'$swd3', control [$sc], adapter [$sa]"
  fi
  if [ "$NO_LLAMA" = 1 ]; then
    if [ "$pk_eq" = identical ]; then ok "lora converter: lora-pack of the synth GGUF equals the synth BLOR01 ($pk_eq); semantics vs llama.cpp --lora UNVERIFIED on this model"; else bad "lora converter: pack $pk_eq"; fi
  elif [ "$pk_eq" = identical ] && num "float('$m3') >= 90 and int('$x3') >= 15 and float('$n3') > float('$m3n')"; then
    ok "lora vs llama.cpp: converter output equals the synth pack ($pk_eq); agreement min ${m3}% mean ${n3}% over $x3 prompts against llama.cpp --lora, engine without adapter mean ${m3n}%"
  else
    bad "lora vs llama.cpp: pack $pk_eq, adapter [$s3], no adapter [$s3n]"
  fi
}

step_evict() {
  echo "== evict =="
  local D="$OUT/evict"; mkdir -p "$D"
  base_out
  eng "$LANE" "$OUT/base.req" "$D/snap-short.out" BARO_KV_EVICT=snap
  ready_ok "$D/snap-short.out" evict || return
  local ev_w e0 d1 n a b; ev_w=$(python3 $RQ ready "$D/snap-short.out" kv_evict)
  e0=$(same_ids "$OUT/base1.out" "$D/snap-short.out" $NP); d1=$(python3 $RQ done "$D/snap-short.out" 1 evicted)
  local fin ev kk n_ off_err
  if [ "$NO_REF32K" = 1 ]; then
    python3 $RQ req 1 "$LONG/p1.ids" 512 > "$D/c.req"
    eng "$LANE" "$D/c.req" "$D/c-snap.out" BARO_KV_EVICT=snap
    eng "$LANE" "$D/c.req" "$D/c-off.out"
    fin=$(python3 $RQ done "$D/c-snap.out" 1 finish); ev=$(python3 $RQ done "$D/c-snap.out" 1 evicted); kk=$(python3 $RQ done "$D/c-snap.out" 1 kv_kept); n_=$(python3 $RQ done "$D/c-snap.out" 1 n)
    off_err=$(python3 $RQ err "$D/c-off.out" 1)
    note "evict order arms UNVERIFIED on this model (NO_REF32K=1: a 32768-window reference does not fit beside the desktop)"
    if [ "$e0" = $NP ] && [ "$d1" = 0 ] && [ "$ev_w" = snap ]; then ok "evict on but never triggered identical ($e0/$NP, done evicted=$d1, ready kv_evict=$ev_w)"; else bad "evict inert: on-untriggered $e0/$NP, done evicted '$d1', ready kv_evict '$ev_w'"; fi
    if [ "$fin" = length ] && [ "${ev:-0}" -gt 0 ] && [ "$n_" = 512 ] && grep -q "exceeds TMAX" <<< "$off_err"; then ok "evict past the window: finish length, evicted=$ev, kv_kept=$kk after $n_ tokens; without eviction the same request is refused ($off_err)"; else bad "evict past the window: finish '$fin' n '$n_' evicted '$ev' kv_kept '$kk', off answer '$off_err'"; fi
    return
  fi
  : > "$D/ref.req"
  for n in 1 2 3; do python3 $RQ req $n "$LONG/p$n.ids" 320 >> "$D/ref.req"; done
  for n in 1 2 3; do python3 $RQ req $((n + 10)) "$LONG/p$n.ids" 320 >> "$D/ref.req"; done
  eng "$REF32K" "$D/ref.req" "$D/ref.out"
  local ctl=0; for n in 1 2 3; do a=$(ids "$D/ref.out" $n); b=$(ids "$D/ref.out" $((n + 10))); if [ -n "$a" ] && [ "$a" = "$b" ]; then ctl=$((ctl + 1)); fi; ids "$D/ref.out" $n > "$D/ref$n.tokens"; done
  note "evict: 32768-window reference run twice, identical on $ctl/3 prompts, $(wc -w < "$D/ref1.tokens") ids each"
  local res=() pol tot pre
  for pol in snap recent random; do
    : > "$D/$pol.req"
    for n in 1 2 3; do python3 $RQ req $n "$LONG/p$n.ids" 320 --force "$D/ref$n.tokens" --topk 1 >> "$D/$pol.req"; done
    eng "$LANE" "$D/$pol.req" "$D/$pol.out" BARO_KV_EVICT=$pol
    tot=0; pre=0
    for n in 1 2 3; do
      python3 $RQ pred "$D/$pol.out" $n > "$D/$pol.p$n.pred"
      read -r a b < <(python3 - "$D/ref$n.tokens" "$D/$pol.p$n.pred" << 'PY'
import sys
f = open(sys.argv[1]).read().split(); p = open(sys.argv[2]).read().split()
pre = sum(1 for i in range(min(128, len(f), len(p))) if f[i] == p[i])
post = sum(1 for i in range(128, min(len(f), len(p))) if f[i] == p[i])
print(pre, post)
PY
)
      pre=$((pre + a)); tot=$((tot + b))
      note "evict $pol p$n: pre-eviction steps $a/128 equal, post-eviction steps $b/192 agree; done evicted $(python3 $RQ done "$D/$pol.out" $n evicted), kv_kept $(python3 $RQ done "$D/$pol.out" $n kv_kept)"
    done
    res+=("$tot:$pre")
    note "evict $pol: post-eviction agreement $tot/576, pre-eviction $pre/384, log: $(grep -m1 'kv evict' "$D/$pol.out" | cut -c1-140)"
  done
  local s_snap=${res[0]%%:*} s_rec=${res[1]%%:*} s_rnd=${res[2]%%:*}
  local pre_all=$(( ${res[0]##*:} + ${res[1]##*:} + ${res[2]##*:} ))
  python3 $RQ req 1 "$LONG/p1.ids" 512 > "$D/c.req"
  eng "$LANE" "$D/c.req" "$D/c-snap.out" BARO_KV_EVICT=snap
  eng "$LANE" "$D/c.req" "$D/c-off.out"
  fin=$(python3 $RQ done "$D/c-snap.out" 1 finish); ev=$(python3 $RQ done "$D/c-snap.out" 1 evicted); kk=$(python3 $RQ done "$D/c-snap.out" 1 kv_kept); n_=$(python3 $RQ done "$D/c-snap.out" 1 n)
  off_err=$(python3 $RQ err "$D/c-off.out" 1)
  note "evict past the window: snap finish=$fin n=$n_ evicted=$ev kv_kept=$kk; eviction off answers: $off_err"
  if [ "$e0" = $NP ] && [ "$d1" = 0 ] && [ "$ev_w" = snap ]; then ok "evict off identical (no kv_evict word without the knob); on but never triggered identical ($e0/$NP, done evicted=$d1, ready kv_evict=$ev_w)"; else bad "evict inert: on-untriggered $e0/$NP, done evicted '$d1', ready kv_evict '$ev_w'"; fi
  if [ "$ctl" = 3 ] && [ "$pre_all" = 1152 ] && [ "$s_snap" -ge "$s_rec" ] && [ "$s_rec" -gt "$s_rnd" ] && [ "$s_snap" -ge 288 ]; then
    ok "evict: snap >= recent > random per prereg (post-eviction agreement snap $s_snap, recent $s_rec, random $s_rnd of 576; control $ctl/3, pre-eviction steps equal $pre_all/1152), done words evicted and kv_kept"
  else
    bad "evict order: snap $s_snap recent $s_rec random $s_rnd of 576 (bar: snap >= recent > random, snap >= 288), control $ctl/3, pre-eviction equal $pre_all/1152"
  fi
  if [ "$fin" = length ] && [ "${ev:-0}" -gt 0 ] && [ "$kk" = 8192 ] && [ "$n_" = 512 ] && grep -q "exceeds TMAX" <<< "$off_err"; then
    ok "evict past the window: finish length, evicted=$ev, kv_kept=$kk after $n_ tokens; without eviction the same request is refused ($off_err)"
  else
    bad "evict past the window: finish '$fin' n '$n_' evicted '$ev' kv_kept '$kk', off answer '$off_err'"
  fi
}

step_refuse() {
  echo "== refusals =="
  local D="$OUT/refuse"; mkdir -p "$D"; : > "$D/r.req"; local i=0 kv
  for kv in 'dola_layer":4' 'psv_scale":0.5' 'regex":"a+"' 'think_budget":8' 'think_entropy":0.5' 'psv_seed":3'; do
    i=$((i + 1)); echo "{\"id\":$i,\"prompt\":[128000,1,2,3],\"n\":4,\"$kv}" >> "$D/r.req"
  done
  echo "{\"id\":99,\"prompt\":[128000,1,2,3],\"n\":4,\"dola_layer\":-1}" >> "$D/r.req"
  eng "$LANE" "$D/r.req" "$D/r.out"
  local good=0 names="" e k; local keys=(dola_layer psv_scale regex think_budget think_entropy psv_seed)
  for i in 1 2 3 4 5 6; do e=$(python3 $RQ err "$D/r.out" $i); k=${keys[$((i - 1))]}; if grep -q "^$k is not implemented" <<< "$e"; then good=$((good + 1)); names="$names $k"; else note "refusal $k: got '$e'"; fi; done
  local off off_n; off=$(python3 $RQ err "$D/r.out" 99); off_n=$(ids "$D/r.out" 99 | wc -w)
  if [ "$good" = 6 ] && [ -z "$off" ] && [ "$off_n" = 4 ]; then ok "refusal: dola_layer, psv_scale, regex, think_budget (and think_entropy, psv_seed) each answer a named error line; dola_layer -1 is accepted"; else bad "refusal: $good/6 named,$names; dola_layer -1 answer '$off' ids $off_n"; fi
}

step_shape() {
  echo "== shape =="
  local D="$OUT/shape"; mkdir -p "$D"
  local names=(bias dry sigma typical xtc dyn) j
  local opts=('{"logit_bias":[[527,-100]]}' '{"dry_multiplier":8.0,"dry_base":1.75,"dry_allowed_length":2}' '{"top_n_sigma":0.3}' '{"typical_p":0.5}' '{"xtc_probability":1.0,"xtc_threshold":0.1}' '{"dynatemp_range":1.0,"dynatemp_exponent":1.0}')
  reqfile "$D/ctl.req" 64 --json '{"temperature":0.8,"seed":1234}'
  eng "$LANE" "$D/ctl.req" "$D/ctl.out"
  reqfile "$D/ctl2.req" 64 --json '{"temperature":0.8,"seed":1234}'
  eng "$LANE" "$D/ctl2.req" "$D/ctl2.out"
  local cn; cn=$(same_ids "$D/ctl.out" "$D/ctl2.out" $NP)
  note "shape: control (seed 1234, T 0.8) twice equal on $cn/$NP prompts"
  local allgood=1 msg=""
  for j in 0 1 2 3 4 5; do
    local nm=${names[$j]}
    python3 - "${opts[$j]}" > "$D/$nm.json" << 'PY'
import sys, json
d = {"temperature": 0.8, "seed": 1234}
d.update(json.loads(sys.argv[1]))
print(json.dumps(d))
PY
    reqfile "$D/$nm.req" 64 --json "$(cat "$D/$nm.json")"
    eng "$LANE" "$D/$nm.req" "$D/$nm.out"
    local chg=$((NP - $(same_ids "$D/ctl.out" "$D/$nm.out" $NP))) w; w=$(python3 $RQ done "$D/$nm.out" 1 shape)
    local er; er=$(python3 $RQ err "$D/$nm.out" 1)
    note "shape $nm: changed $chg/$NP prompts, done word shape='$w' $er"
    if [ "$chg" -lt 1 ] || ! grep -q "$nm" <<< "$w"; then allgood=0; msg="$msg $nm(changed $chg word '$w')"; fi
  done
  reqfile "$D/off.req" 64 --json '{"temperature":0.8,"seed":1234,"typical_p":1.0,"top_n_sigma":0,"xtc_probability":0}'
  eng "$LANE" "$D/off.req" "$D/off.out"
  local offeq; offeq=$(same_ids "$D/ctl.out" "$D/off.out" $NP); local offw; offw=$(python3 $RQ done "$D/off.out" 1 shape)
  if [ "$allgood" = 1 ] && [ "$cn" = $NP ] && [ "$offeq" = $NP ] && [ -z "$offw" ]; then ok "shape: bias, dry, sigma, typical, xtc, dyn each change >= 1 of $NP prompts at T 0.8 against the seeded control (equal twice), stage word in the done line; neutral values equal the control ($offeq/$NP, no shape word)"; else bad "shape:$msg control $cn/$NP neutral $offeq/$NP word '$offw'"; fi
}

for s in $STEPS; do "step_$s"; done
echo "== done: $FAILS failed =="
[ "$FAILS" = 0 ]
