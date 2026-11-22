#!/usr/bin/env bash
# metis-parity: host columns of the Metis tool-parity matrix (lane tool-parity, 2026-11-21; phone column: w04, same cases).
#   metis-parity.sh cases TOOLGATE_DIR OUT.jsonl [APP.jsonl]
#       one case per line {case, want, body}: tg-<kind>-NN from TOOLGATE_DIR/q.txt + want.txt (body = metis-chat.sh --req, the
#       exact first-turn request), then app-NN from w04's APP.jsonl lines {case, messages, tools}.
#   metis-parity.sh render BARO.gguf LLAMA.gguf CASES.jsonl OUT_DIR
#       starts llama-server (--jinja, NGL 99) and tools/baro serve, then per case: llama /apply-template + /tokenize
#       (add_special, parse_special: llama's own chat path) against baro /apply-template (the exact text + ids its chat
#       path prefills). Writes OUT_DIR/{host-prompts,baro-prompts,verdict}.jsonl. Exit 0 only when every case has equal
#       prompt bytes AND equal ids. tools/baro env passes through: unset BARO_NEURONS is the tools/baro default (on).
#       Run inside `gpu-wait run --shared --vram 2 --timeout 300 --`.
#   metis-parity.sh toolcmp LLAMA_TG_DIR BARO_TG_DIR OUT_DIR
#       (writes only OUT_DIR) two metis-toolgate.sh out dirs, same q.txt: per row same_calls (every call name+args equal, in order), first_call,
#       final (answer text) equal; used counts. Bar (docs/plans/2026-11-21-tool-parity-prereg.md): same_calls >= N-2 and
#       |used_baro - used_llama| <= 1. Exit 0 pass, 1 fail.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
cmd=${1:?cases|render|toolcmp}; shift

up() {  # $1 port $2 pid $3 log: wait for /health 200
  for _ in $(seq 1200); do curl -sf "localhost:$1/health" > /dev/null 2>&1 && return 0; kill -0 "$2" 2>/dev/null || break; sleep 0.5; done
  fail server "port $1 did not come up (see $3)"
}
servers() {  # uses B L C O: llama-server on LPORT, tools/baro serve on BPORT, both killed on exit; arms.txt in O
  mkdir -p "$O"; [ -s "$C" ] || fail data "$C empty"
  LB=${LLAMA_BIN:-$HOME/Models/llama.cpp/build/bin}; LP=${LPORT:-8797}; BP=${BPORT:-8798}
  LD_LIBRARY_PATH=$LB "$LB/llama-server" -m "$L" --jinja -ngl "${NGL:-99}" -c "${CTX:-32768}" --port "$LP" > "$O/llama.log" 2>&1 & LS=$!
  "$R/tools/baro" serve "$B" --port "$BP" > "$O/baro.log" 2>&1 & BS=$!
  trap 'kill $LS $BS 2>/dev/null || true; wait 2>/dev/null || true' EXIT
  up "$LP" "$LS" "$O/llama.log"; up "$BP" "$BS" "$O/baro.log"
  { echo "BARO_NEURONS=${BARO_NEURONS-unset(tools/baro default)} BARO_TMAX=${BARO_TMAX-unset} llama=$L sha256=$(sha256sum "$L" | cut -c1-16)"
    grep -m1 '^receipt:' "$O/baro.log" || true; grep -m1 'build:' "$O/llama.log" || true; } > "$O/arms.txt"
}

case $cmd in
cases)
  D=${1:?TOOLGATE_DIR}; O=${2:?OUT.jsonl}; A=${3:-}
  [ -s "$D/q.txt" ] && [ -s "$D/want.txt" ] || fail data "$D/q.txt or want.txt missing"
  [ "$(wc -l < "$D/q.txt")" -eq "$(wc -l < "$D/want.txt")" ] || fail data "q.txt and want.txt differ in length"
  : > "$O"
  declare -A n=()
  while IFS= read -r q <&3 && read -r kind tool <&4; do
    n[$kind]=$(( ${n[$kind]:-0} + 1 ))
    Q8=0 "$H/metis-chat.sh" x.gguf --req "$q" | jq -c --arg c "$(printf 'tg-%s-%02d' "$kind" "${n[$kind]}")" --arg w "$tool" \
      '{case: $c, want: $w, body: .}' >> "$O"
  done 3< "$D/q.txt" 4< "$D/want.txt"
  if [ -n "$A" ]; then  # app cases: w04's messages + tools verbatim, the same max_tokens/temperature as the tg bodies
    jq -c --slurpfile b <(head -1 "$O") '{case, want: null, body: ({messages, tools} + ($b[0].body | {max_tokens, temperature, neurons}))}' "$A" >> "$O"
  fi
  echo "cases: $(wc -l < "$O") -> $O"
  ;;
render)
  B=${1:?BARO.gguf}; L=${2:?LLAMA.gguf}; C=${3:?CASES.jsonl}; O=${4:?OUT_DIR}
  servers
  : > "$O/host-prompts.jsonl"; : > "$O/baro-prompts.jsonl"; : > "$O/verdict.jsonl"
  while IFS= read -r row; do
    c=$(jq -r .case <<< "$row"); body=$(jq -c '.body' <<< "$row")  # the harness bytes, neurons field included
    lj=$(curl -sf "localhost:$LP/apply-template" -H 'Content-Type: application/json' --data-binary "$body") || fail llama "$c /apply-template"
    lt=$(jq -c '{content: .prompt, add_special: true, parse_special: true}' <<< "$lj" \
      | curl -sf "localhost:$LP/tokenize" -H 'Content-Type: application/json' --data-binary @-) || fail llama "$c /tokenize"
    bj=$(curl -sf "localhost:$BP/apply-template" -H 'Content-Type: application/json' --data-binary "$body") || fail baro "$c /apply-template"
    ls=$(jq -j .prompt <<< "$lj" | sha256sum | cut -c1-64); bs=$(jq -j .prompt <<< "$bj" | sha256sum | cut -c1-64)
    jq -nc --arg c "$c" --arg s "$ls" --argjson p "$lj" --argjson t "$lt" '{case: $c, prompt: $p.prompt, prompt_sha: $s, prompt_ids: $t.tokens}' >> "$O/host-prompts.jsonl"
    jq -nc --arg c "$c" --arg s "$bs" --argjson p "$bj" '{case: $c, prompt: $p.prompt, prompt_sha: $s, prompt_ids: $p.tokens}' >> "$O/baro-prompts.jsonl"
    jq -nc --arg c "$c" --arg ls "$ls" --arg bs "$bs" --argjson t "$lt" --argjson b "$bj" \
      '{case: $c, bytes_eq: ($ls == $bs), ids_eq: ($t.tokens == $b.tokens), n_llama: ($t.tokens | length), n_baro: ($b.tokens | length),
        first_diff: ([range([$t.tokens, $b.tokens] | map(length) | min) as $i | select($t.tokens[$i] != $b.tokens[$i]) | $i][0])}' >> "$O/verdict.jsonl"
  done < "$C"
  N=$(wc -l < "$O/verdict.jsonl"); [ "$N" -eq "$(wc -l < "$C")" ] && [ "$N" -gt 0 ] || fail count "$N verdicts for $(wc -l < "$C") cases"
  E=$(jq -s 'map(select(.bytes_eq and .ids_eq)) | length' "$O/verdict.jsonl")
  echo "render: $E/$N cases bytes+ids equal ($(head -1 "$O/arms.txt"))" | tee "$O/summary.txt"
  jq -c 'select((.bytes_eq and .ids_eq) | not)' "$O/verdict.jsonl" | sed -n 1,5p  # no head: SIGPIPE under pipefail
  [ "$E" -eq "$N" ] || fail render "$((N - E)) of $N cases differ (see $O/verdict.jsonl)"
  ;;
toolcmp)
  A=${1:?LLAMA_TG_DIR}; BT=${2:?BARO_TG_DIR}; B=${3:?OUT_DIR}; mkdir -p "$B"
  cp "$BT/out.jsonl" "$BT/score.jsonl" "$BT/q.txt" "$B/" 2>/dev/null || [ "$BT" -ef "$B" ] || fail data "$BT has no out/score/q"
  cmp -s "$A/q.txt" "$B/q.txt" || fail data "q.txt differs between $A and $B"
  N=$(wc -l < "$A/q.txt")
  for f in "$A/out.jsonl" "$B/out.jsonl" "$A/score.jsonl" "$B/score.jsonl"; do [ "$(wc -l < "$f")" -eq "$N" ] || fail count "$f rows != $N"; done
  # healthy reference (codex review): two empty arms agree 56/56, so the llama arm must itself call and use tools
  UA0=$(jq -s 'map(select(.used)) | length' "$A/score.jsonl")
  [ "$UA0" -ge $((N / 2)) ] || fail VOID "reference arm used $UA0/$N (< N/2): parity against a broken reference proves nothing"
  paste -d'\n' "$A/out.jsonl" "$B/out.jsonl" | jq -sc '. as $r | [range(0; length; 2) as $i | {row: ($i / 2 + 1), q: $r[$i].q,
      same_calls: (($r[$i].calls | map({name, args})) == ($r[$i + 1].calls | map({name, args}))),
      first_call: (($r[$i].calls[0] // null | if . then {name, args} else . end) == ($r[$i + 1].calls[0] // null | if . then {name, args} else . end)),
      final: ($r[$i].answer == $r[$i + 1].answer), n_llama: ($r[$i].calls | length), n_baro: ($r[$i + 1].calls | length)}][]' > "$B/toolcmp.jsonl"
  # SKIP="42 ...": rows left out of every count (a prereg deviation names them); N shrinks with them
  sk=$(jq -nc --arg s "${SKIP:-}" '$s | split(" ") | map(select(. != "") | tonumber)')
  jq -c --argjson k "$sk" 'select(.row as $r | $k | index($r) | not)' "$B/toolcmp.jsonl" > "$B/toolcmp.kept.jsonl"; mv "$B/toolcmp.kept.jsonl" "$B/toolcmp.jsonl"
  N=$(wc -l < "$B/toolcmp.jsonl")
  S=$(jq -s 'map(select(.same_calls)) | length' "$B/toolcmp.jsonl"); F=$(jq -s 'map(select(.first_call)) | length' "$B/toolcmp.jsonl")
  T=$(jq -s 'map(select(.final)) | length' "$B/toolcmp.jsonl")
  used() { jq -s --argjson k "$sk" '[to_entries[] | select((.key + 1) as $r | $k | index($r) | not) | select(.value.used)] | length' "$1"; }
  UA=$(used "$A/score.jsonl"); UB=$(used "$B/score.jsonl")
  D=$(( UB > UA ? UB - UA : UA - UB ))
  echo "toolcmp: same_calls $S/$N first_call $F/$N final_text $T/$N used llama $UA baro $UB" | tee "$B/toolcmp.txt"
  [ "$S" -ge $((N - 2)) ] && [ "$D" -le 1 ] || fail toolcmp "bar same_calls >= $((N - 2)) and |used diff| <= 1 (see $B/toolcmp.jsonl)"
  echo "PASS toolcmp" | tee -a "$B/toolcmp.txt"
  ;;
tg)  # tg ARM OUT_DIR [js|bw|all]: metis-toolgate of one prereg arm (L8 | L | B) into OUT_DIR/PART, arm record in arms.txt
  arm=${1:?L8|L|B}; part=${3:-all}; O=${2:?OUT_DIR}/$part; mkdir -p "$O"
  G=${GATE:-$HOME/Projects/mojo/mojo-baro/.work/mx/gate}; D=${TOOLDATA:-$HOME/Projects/mojo/mojo-baro/.work/tooldata}
  export PORT=${PORT:-8861}  # lane-unique: metis-toolgate's default 8795 scored another lane's server (aa5d6d2)
  case $arm in
    L8) export ENGINE=llama Q8=1 NGL=99 CTX=32768; M=$G/metis-73m-x4096.q8_0.gguf ;;
    L) export ENGINE=llama Q8=0 NGL=99 CTX=32768; M=$G/metis-73m-x4096.gguf ;;
    L8x)  # L8 with llama-server's slot clamp lifted: n_ctx_slot = min(-c, n_ctx_train) = 4096 otherwise, baro runs to TMAX
      export ENGINE=llama Q8=1 NGL=99 CTX=32768 LLAMA_ARGS="--override-kv qwen3.context_length=int:32768"; M=$G/metis-73m-x4096.q8_0.gguf ;;
    B) export ENGINE=baro; M=${BAKE:-$HOME/Projects/mojo/mojo-baro/.work/spark-mx/metis-73m-x4096.baro.gguf} ;;
    *) fail args "arm $arm (L8 | L | B)" ;;
  esac
  case $part in js) n=(30 0 0 0) ;; bw) n=(0 20 10 0) ;; br) n=(0 20 0 0) ;; web) n=(0 0 10 0) ;; all) n=(30 20 10 0) ;;
    *) fail args "part $part (js | bw | br | web | all)" ;; esac
  echo "arm=$arm part=$part model=$M sha256=$(sha256sum "$M" | cut -c1-64) $(env | grep -E '^(ENGINE|Q8|NGL|CTX|LLAMA_ARGS|PORT)=' | sort | tr '\n' ' ')" > "$O/arms.txt"
  "$H/metis-toolgate.sh" "$M" "$D" "$O" "${n[@]}"
  grep -E '^(receipt:|engine pool ready|build:)|port bound|n_ctx_slot' "$R/.work/metis-chat-server.$PORT.log" | cut -c1-300 >> "$O/arms.txt" || true
  ;;
join)  # join OUT_DIR [PARTS]: OUT_DIR/{js,bw} (or e.g. "js br web") -> OUT_DIR/all, in the order of one 30 20 10 0 run
  O=${1:?OUT_DIR}; read -ra ps <<< "${2:-js bw}"; mkdir -p "$O/all"
  for f in q.txt want.txt out.jsonl score.jsonl arms.txt; do
    for p in "${ps[@]}"; do [ -s "$O/$p/$f" ] || fail data "$O/$p/$f missing"; cat "$O/$p/$f"; done > "$O/all/$f"
  done
  echo "join: $(wc -l < "$O/all/q.txt") rows -> $O/all"
  ;;
gen)  # gen BARO.gguf LLAMA.gguf PROMPTS.jsonl OUT_DIR: greedy raw generation from each line's prompt_ids on both servers
  # (no chat parser: llama /completion, baro /v1/completions); OUT_DIR/{llama,baro}-gen.jsonl {case, prompt_sha, ids, reply, n_gen, finish}
  B=${1:?BARO.gguf}; L=${2:?LLAMA.gguf}; C=${3:?PROMPTS.jsonl}; O=${4:?OUT_DIR}; export BARO_TMAX=${BARO_TMAX:-32768} BARO_NEURONS=0
  servers
  : > "$O/llama-gen.jsonl"; : > "$O/baro-gen.jsonl"; NP=${NPRED:-16000}
  while IFS= read -r row; do
    c=$(jq -r .case <<< "$row"); s=$(jq -r .prompt_sha <<< "$row")
    jq -c --argjson n "$NP" '{prompt: .prompt_ids, n_predict: $n, temperature: 0, cache_prompt: false, return_tokens: true}' <<< "$row" \
      | curl -sf "localhost:$LP/completion" -H 'Content-Type: application/json' --data-binary @- \
      | jq -c --arg c "$c" --arg s "$s" '{case: $c, prompt_sha: $s, ids: .tokens, reply: .content, n_gen: (.tokens | length), finish: (if .stop_type == "limit" then "length" else "stop" end)}' >> "$O/llama-gen.jsonl" \
      || fail llama "$c /completion"
    jq -c --argjson n "$NP" '{prompt: .prompt_ids, max_tokens: $n, temperature: 0}' <<< "$row" \
      | curl -sf "localhost:$BP/v1/completions" -H 'Content-Type: application/json' --data-binary @- \
      | jq -c --arg c "$c" --arg s "$s" '.choices[0] | {case: $c, prompt_sha: $s, ids: .tokens, reply: .text, n_gen: (.tokens | length), finish: .finish_reason}' >> "$O/baro-gen.jsonl" \
      || fail baro "$c /v1/completions"
  done < "$C"
  N=$(wc -l < "$C"); E=$(paste -d'\n' "$O/llama-gen.jsonl" "$O/baro-gen.jsonl" | jq -s '[range(0; length; 2) as $i | select(.[$i].ids == .[$i + 1].ids)] | length')
  echo "gen: llama vs baro generated ids equal $E/$N" | tee "$O/summary.txt"
  ;;
phonecmp)  # phonecmp GEN.jsonl PHONE.jsonl: reply text per case, special-token text removed on both sides (the phone keeps
  # none); a phone row that stopped on `length` (max new 1024) compares as a prefix
  G=${1:?GEN.jsonl}; P=${2:?PHONE.jsonl}
  jq -sc --slurpfile p "$P" 'def n: gsub("<think>|</think>|<tool_call>|</tool_call>|<\\|im_end\\|>"; "");
    ($p | map({(.case): .}) | add) as $ph
    | [.[] | . as $h | $ph[$h.case] as $q | select($q != null) | ($h.reply | n) as $a | ($q.reply | n) as $b
      | {case: $h.case, sha_eq: ($h.prompt_sha == $q.prompt_sha), eq: (if $q.finish == "length" then ($a | startswith($b)) else $a == $b end)}]
    | {n: length, sha_eq: map(select(.sha_eq)) | length, reply_eq: map(select(.eq)) | length, miss: map(select(.eq | not) | .case)}' "$G"
  ;;
turn2)  # turn2 CASES.jsonl TG_DIR OUT.jsonl: per row with a first call, the turn-2 request from that call + its stored result
  C=${1:?CASES.jsonl}; T=${2:?TG_DIR}; O=${3:?OUT.jsonl}
  [ "$(wc -l < "$C")" -eq "$(wc -l < "$T/out.jsonl")" ] || fail count "$C and $T/out.jsonl differ in rows"
  paste -d'\n' "$C" "$T/out.jsonl" | jq -sc '. as $r | range(0; length; 2) as $i | $r[$i] as $c | $r[$i + 1].calls[0] as $k
    | select($k != null) | {case: ($c.case + "-t2"), want: $c.want, body: ($c.body | .messages += [
        {role: "assistant", content: "", tool_calls: [{id: "call0", type: "function", function: {name: $k.name, arguments: ($k.args | tojson)}}]},
        {role: "tool", tool_call_id: "call0", content: $k.result}])}' > "$O"
  echo "turn2: $(wc -l < "$O") cases -> $O"
  ;;
*) fail args "cases|render|toolcmp|tg|join|turn2|gen|phonecmp" ;;
esac
