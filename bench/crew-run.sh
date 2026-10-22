#!/usr/bin/env bash
# usage: L=10 N=20 bench/crew-run.sh OUTDIR   (re-execs under gpu-wait; 4 engines on one weight copy)
# Crew experiment 1 (bench/crew-prereg.md). Engine 0 = speaker D, engines 1..3 = workers.
# Arms: S single, SC vote of 3 workers, T text crew, Tn noise-notes control, L state handoff of worker 1 to D
# over /v1/ipc/fork, Lx state of another item. Identity gate: L ids must equal T ids (same prompt ids by construction).
set -euo pipefail
cd "$(dirname "$0")/.."; export LC_ALL=C
. bench/min16k.sh
echo "FAIL BLOCKED: four engines at the 16K floor need about 26.5 GiB (speaker and worker 1 f32 at 16384, two int8 workers); the card has 24. Use bench/team-run.sh (3 int8 engines, 32768) or bench/crew-handoff.sh (2 f32 engines, 16384)."; exit 1
out=$(realpath -m "${1:?usage: bench/crew-run.sh OUTDIR}"); mkdir -p "$out"
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec gpu-wait run --priority ${PRIO:-90} --vram 22 --timeout ${TIMEOUT:-3000} -- env GPU_WAITING_ROOM_JOB=1 L="${L:-10}" N="${N:-20}" GEN="${GEN:-700}" HARD="${HARD:-}" P1ONLY="${P1ONLY:-0}" WFMT="${WFMT:-terse}" ENG="${ENG:-}" TMAXV="${TMAXV:-3072}" ENGW="${ENGW:-}" TMAXW="${TMAXW:-2048}" WCAP="${WCAP:-1100}" PATH="$PATH" "$PWD/bench/crew-run.sh" "$out"
fi
L=${L:-10}; N=${N:-20}; GEN=${GEN:-700}; port=${PORT:-8270}
eng=$(realpath ${ENG:-.work/bake27/engine-lean}); pack=$(realpath .work/bake27/verify3/pack); tok=$(realpath .work/crew/tok/tokenizer.json)
shim=$(realpath .work/shim-build/libamarbaro_shim.so); serve=serve/target/release/baro-serve; rec=$out/weights.rec
fail() { echo "FAIL $1: $2"; exit 1; }
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )); [ "$used" -lt 2560 ] || fail preflight "vram_used ${used} MiB"
pids=(); stop_all() { for p in "${pids[@]}"; do kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }; trap stop_all EXIT
for i in 0 1 2 3; do
  e=$eng; t=${TMAXV:-3072}; if [ "$i" -ge 2 ] && [ -n "${ENGW:-}" ]; then e=$(realpath $ENGW); t=${TMAXW:-2048}; fi
  w=(BARO_WEIGHTS_IMPORT="$rec"); [ "$i" = 0 ] && w=(BARO_WEIGHTS_EXPORT="$rec")
  setsid env "${w[@]}" BARO_EMBD_HOST=1 BARO_PACK="$pack" BARO_SPEC=1 BARO_MEGA=1 BARO_TMAX=$t BARO_SHIM_LIB="$shim" BARO_VRAM_LOG=1 \
    "$serve" --engine "$eng" --pack "$pack" --tokenizer "$tok" --port $((port + i)) > "$out/serve-$i.out" 2> "$out/serve-$i.err" &
  pids+=($!)
  for _ in $(seq 180); do curl -sf "http://127.0.0.1:$((port + i))/health" >/dev/null 2>&1 && break; sleep 1; done
  curl -sf "http://127.0.0.1:$((port + i))/health" >/dev/null || fail "health $i" "$out/serve-$i.err"
done
grep -q "weights exported over IPC" "$out/serve-0.err" || fail readback "engine 0 exported no weights"
for i in 1 2 3; do grep -q "weights imported over IPC" "$out/serve-$i.err" || fail readback "engine $i imported no weights"; done
echo "L=$L N=$N GEN=$GEN eng=$(basename $eng) tmax=${TMAXV:-3072} workers23=$(basename ${ENGW:-$eng}):${TMAXW:-same} engines=4 spec=1 vram_mib=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )) commit=$(git rev-parse --short HEAD)" > "$out/arm.txt"

check_fw() { if grep -q "fail word: [1-9]" "$out"/serve-*.err; then echo "FAIL fail-word: $(grep -l "fail word: [1-9]" "$out"/serve-*.err | tr "\n" " ")NOT-RESIDENT, tokens invalid"; exit 1; fi; }
post() { local b c; b=$(curl -s -w "\n%{http_code}" -X POST "http://127.0.0.1:$1$2" -H 'content-type: application/json' -d "$3"); c=${b##*$'\n'}; b=${b%$'\n'*}; if [ "${c:-0}" -ge 400 ] || [ "${c:-0}" = 0 ]; then echo "FAIL http $c $2: ${b:0:300}" >&2; exit 1; fi; printf '%s' "$b"; }
tok_ids() { post $1 /tokenize "$(jq -n --arg c "$2" '{content:$c,add_special:false}')" | jq -c .tokens; }
gen() { post $1 /v1/completions "{\"prompt\":$2,\"max_tokens\":${3:-$GEN},\"temperature\":0,\"spec\":true}"; }
txt() { jq -r '.choices[0].text // .text // empty'; }
ids_of() { jq -c '.choices[0].tokens // .tokens // []'; }
ansp() { { printf 'ANSWER:'; cat; } | ans; }
ans() { grep -o 'ANSWER:[ ]*-\?[0-9]\+' | tail -1 | grep -o -- '-\?[0-9]\+$' || true; }

.work/crew_tasks "$L" "$N" 11 ${HARD:+$HARD} > "$out/tasks.json"
HEAD_='<|im_start|>user\n'; TAIL_='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
R1='\n\nUse the example format. This task has '$L' instructions: write exactly '$L' numbered lines, then ANSWER.'
R2='\n\nUse the example format. This task has '$L' instructions: write exactly '$L' numbered lines, check each calculation, then ANSWER.'
R3='\n\nUse the example format. This task has '$L' instructions: write exactly '$L' numbered lines, then recompute the sum, then ANSWER.'
V1='\n\nSolve step by step, recomputing each value carefully. End with ANSWER: n.'
V2='\n\nWork through the steps in order and double check each calculation. End with ANSWER: n.'
V3='\n\nTrack a, b, c, d after every step and verify the final sum. End with ANSWER: n.'
EX='Example. Start: a=2, b=3, c=4, d=5. Set a to a plus b, keep the last two digits. Set c to c times a, keep the last two digits. What is a+b+c+d?\n1: a = 2 + 3 = 5. State a=5 b=3 c=4 d=5\n2: c = 4 * 5 = 20. State a=5 b=3 c=20 d=5\nANSWER: 33\n\nNow do this one, same format, no other text.\n'
mk() { printf -v MK "$HEAD_%s$1$TAIL_" "$2"; }
for i in $(seq 0 $((N-1))); do
  task=$(jq -r ".[$i].prompt" "$out/tasks.json"); echo "$task" > "$out/t$i.task"
  for k in 1 2 3; do r=R$k
    if [ "${WFMT:-terse}" = verbose ]; then rv=V$k; mk "${!rv}" "$task"; pf=""; wn=${WCAP:-1100}; else printf -v ext "$EX%s" "$task"; mk "${!r}" "$ext"; pf="1:"; wn=560; fi
    ( gen $((port + k)) "$(tok_ids $((port + k)) "${MK}$pf")" $wn | txt > "$out/w$k-$i.txt" ) &
    wp[$k]=$!
  done
  mk '\n\nSolve step by step. End with ANSWER: n.' "$task"; gen $port "$(tok_ids $port "$MK")" 1500 | txt > "$out/S-$i.txt"
  wait ${wp[1]} ${wp[2]} ${wp[3]}
  check_fw; echo "phase1 item $i" >> "$out/progress.txt"
done
if [ "${P1ONLY:-0}" = 1 ]; then
  for a in S w1 w2 w3; do c=0; for i in $(seq 0 $((N-1))); do e=$(jq -r ".[$i].expected" "$out/tasks.json"); [ "$(ans < "$out/$a-$i.txt")" = "$e" ] && c=$((c+1)); done; echo "$a correct $c / $N" | tee -a "$out/arm.txt"; done
  c=0; for i in $(seq 0 $((N-1))); do e=$(jq -r ".[$i].expected" "$out/tasks.json"); v=$(for k in 1 2 3; do ans < "$out/w$k-$i.txt"; done | { grep . || true; } | sort | uniq -c | sort -rn | awk 'NR==1{print $2}' || true); [ "$v" = "$e" ] && c=$((c+1)); done; echo "vote correct $c / $N" | tee -a "$out/arm.txt"
  exit 0
fi
res() { jq -nc --arg a "$1" --arg i "$2" --arg ans "$3" --arg e "$4" --arg w "$5" '{arm:$a,item:($i|tonumber),ans:$ans,ok:($ans==$e),wall_s:($w|tonumber)}' >> "$out/results.jsonl"; }
for i in $(seq 0 $((N-1))); do
  printf -v pre0 "$HEAD_%s\n\nNotes from colleague 1:\n%s" "$(< "$out/t$i.task")" "1:$(< "$out/w1-$i.txt")"
  tok_ids $port "$pre0" > "$out/ip-$i.json"
done
: > "$out/results.jsonl"
for i in $(seq 0 $((N-1))); do
  e=$(jq -r ".[$i].expected" "$out/tasks.json"); task=$(< "$out/t$i.task")
  w1="1:$(< "$out/w1-$i.txt")"; w2="1:$(< "$out/w2-$i.txt")"; w3="1:$(< "$out/w3-$i.txt")"
  res S $i "$(ans < "$out/S-$i.txt")" $e 0
  a1=$(ans < "$out/w1-$i.txt"); a2=$(ans < "$out/w2-$i.txt"); a3=$(ans < "$out/w3-$i.txt")
  v=$(printf '%s\n%s\n%s\n' "$a1" "$a2" "$a3" | { grep . || true; } | sort | uniq -c | sort -rn | awk 'NR==1{print $2}' || true); res SC $i "${v:-$a1}" $e 0
  printf -v pre "$HEAD_%s\n\nNotes from colleague 1:\n%s" "$task" "$w1"
  printf -v suf "\n\nNotes from colleague 2:\n%s\n\nNotes from colleague 3:\n%s\n\nCompare the three notes. If they agree, give that result. If not, recompute the first differing step. Reply in at most four lines, the last line ANSWER: n.${TAIL_}ANSWER:" "$w2" "$w3"
  ip=$(tok_ids $port "$pre"); is=$(tok_ids $port "$suf")
  nz=$(printf '%s %s %s' "$w1" "$w2" "$w3" | tr -s ' \n' '\n\n' | shuf --random-source=<(yes) | tr '\n' ' ')
  printf -v nzp "$HEAD_%s\n\nNotes from colleague 1:\n%s${TAIL_}ANSWER:" "$task" "$nz"; inz=$(tok_ids $port "$nzp")
  all=$(jq -nc --argjson a "$ip" --argjson b "$is" '$a+$b')
  t0=$(date +%s.%N); rT=$(gen $port "$all"); t1=$(date +%s.%N); echo "$rT" | txt > "$out/T-$i.txt"; echo "$rT" | ids_of > "$out/T-$i.ids"
  res T $i "$(ansp < "$out/T-$i.txt")" $e $(awk "BEGIN{print $t1 - $t0}")
  rT2=$(gen $port "$all"); echo "$rT2" | ids_of > "$out/T2-$i.ids"; res T2 $i "$(echo "$rT2" | txt | ansp)" $e 0
  rT3=$(gen $port "$all"); echo "$rT3" | ids_of > "$out/T3-$i.ids"; res T3 $i "$(echo "$rT3" | txt | ansp)" $e 0
  if [ "$(< "$out/T3-$i.ids")" = "$(< "$out/T2-$i.ids")" ]; then echo "T3==T2 ids item $i" >> "$out/identity.txt"; else echo "T3!=T2 ids item $i" >> "$out/identity.txt"; fi
  t0=$(date +%s.%N); rN=$(gen $port "$inz"); t1=$(date +%s.%N)
  res Tn $i "$(echo "$rN" | txt | ansp)" $e $(awk "BEGIN{print $t1 - $t0}")
  for arm in L Lx; do
    j=$i; [ $arm = Lx ] && j=$(( (i + N - 1) % N ))
    cid=$(post $((port + 1)) /v1/checkpoints "$(jq -nc --argjson p "$(cat "$out/ip-$j.json")" '{prompt:$p,ttl_s:900,max_tokens:1,spec:true}')" | jq -r .checkpoint.id)
    t0=$(date +%s.%N)
    rL=$(post $((port + 1)) /v1/ipc/fork "$(jq -nc --arg c "$cid" --arg t "127.0.0.1:$port" --argjson s "$is" --argjson n $GEN '{checkpoint:$c,target:$t,suffix:$s,max_tokens:$n,temperature:0,spec:true}')")
    t1=$(date +%s.%N); echo "$rL" > "$out/$arm-$i.raw"
    curl -s -X DELETE "http://127.0.0.1:$((port + 1))/v1/checkpoints/$cid" >/dev/null
    res $arm $i "$(echo "$rL" | txt | ansp)" $e $(awk "BEGIN{print $t1 - $t0}")
    [ $arm = L ] && { if [ "$(echo "$rL" | ids_of)" = "$(< "$out/T2-$i.ids")" ]; then echo "L==T2 ids item $i" >> "$out/identity.txt"; else echo "L!=T2 ids item $i" >> "$out/identity.txt"; fi; }
  done
  check_fw; echo "phase2 item $i" >> "$out/progress.txt"
done
for a in S SC T T2 Tn L Lx; do echo "$a correct $(jq -s "[.[]|select(.arm==\"$a\" and .ok)]|length" "$out/results.jsonl") / $N  median_wall_s $(jq -s "[.[]|select(.arm==\"$a\")|.wall_s]|sort|.[length/2|floor]" "$out/results.jsonl")" | tee -a "$out/arm.txt"; done
echo "identity L==T2: $(grep -c '^L==T2' "$out/identity.txt" || true) / $N   noise floor T3==T2: $(grep -c '^T3==T2' "$out/identity.txt" || true) / $N" | tee -a "$out/arm.txt"
agree() { jq -s --arg a "$1" --arg b "$2" '[group_by(.item)[]|select((map(select(.arm==$a))|length)>0 and (map(select(.arm==$b))|length)>0)|(map(select(.arm==$a))[0].ans)==(map(select(.arm==$b))[0].ans)]|map(select(.))|length' "$out/results.jsonl"; }
echo "answer agreement: L~T2 $(agree L T2)/$N  T3~T2 floor: $(agree T3 T2)/$N  Lx~T2 $(agree Lx T2)/$N" | tee -a "$out/arm.txt"
