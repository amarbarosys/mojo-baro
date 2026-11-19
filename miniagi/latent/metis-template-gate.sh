#!/usr/bin/env bash
# metis-template-gate: the training text (cotfmt toolj, METIS_COMPACT=1) must be byte-equal to what llama-server renders through
# metis.jinja with metis-tools.json for the same conversation, followed by a next user turn. Rows hold quotes, newlines and
# backslashes in arguments and two tool steps. CPU only.
#   metis-template-gate.sh [MODEL.gguf]   (any Metis GGUF; only its tokenizer/template plumbing is used)
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
M=${1:-$R/.work/proto/metis-63m-proto.gguf}; LB=${LLAMA_BIN:-$HOME/Models/llama.cpp/build/bin}; PORT=${PORT:-8793}
W=$R/.work/template-gate; mkdir -p "$W"
[ -x "$R/.work/cotfmt" ] || fail build "$R/.work/cotfmt missing (mojo build miniagi/latent/cotfmt.mojo -I . -I miniagi/latent -o .work/cotfmt)"
cat > "$W/rows.jsonl" <<'EOF'
{"q": "How many lines has docs/BASELINE.md?", "steps": [{"think": "Read the file and count lines.", "name": "run_js", "key": "code", "val": "const t = await tools.read(\"docs/BASELINE.md\");\nreturn t.split(\"\\n\").length;", "result": "412"}], "think": "The tool counted 412.", "answer": "docs/BASELINE.md has 412 lines."}
{"q": "What is 3*4 plus our zinit note?", "steps": [{"think": "First the product.", "name": "calc", "key": "expr", "val": "3*4", "result": "12"}, {"think": "Now the notes.", "name": "brain_ask", "key": "query", "val": "zinit \"zero\" init", "result": "LocalTraining/methods-63m.md:20-20 | | Zero-init wo, w2 |"}], "think": "Both found.", "answer": "12; zinit is in methods-63m.md."}
EOF
METIS_COMPACT=1 "$R/.work/cotfmt" toolj "$W/rows.jsonl" "$W/train.txt" > /dev/null || fail cotfmt "toolj failed"
LD_LIBRARY_PATH=$LB "$LB/llama-server" -m "$M" --jinja --chat-template-file "$H/metis.jinja" -ngl 0 --port "$PORT" -c 0 > "$W/server.log" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "localhost:$PORT/health" > /dev/null 2>&1 && break; sleep 0.5; done
curl -sf "localhost:$PORT/health" > /dev/null || fail server "llama-server did not come up ($W/server.log)"
SYS=$(sed -n '1s/.*set sys = "\(.*\)" -%}$/\1/p' "$H/metis.jinja")  # the template's own default: one source
[ -n "$SYS" ] || fail sys "no default system prompt on line 1 of $H/metis.jinja"
CSYS=$(sed -n "s/^  SYS=\${METIS_SYS:-'\(.*\)'}\$/\1/p" "$H/metis-chat.sh")
[ "$CSYS" = "$SYS" ] || fail chat-sys "metis-chat.sh SYS differs from metis.jinja's default"
TOOLS=$(jq -c . "$H/metis-tools.json")
n=0; pass=0
while IFS= read -r row; do
  n=$((n + 1))
  msgs=$(jq -c --arg s "$SYS" '[{role: "system", content: $s}, {role: "user", content: .q}]
    + ([.steps | to_entries[] | .key as $i | .value | [{role: "assistant", content: "", reasoning_content: .think,
        tool_calls: [{type: "function", id: "c\($i)", function: {name: .name, arguments: {(.key): .val}}}]},
        {role: "tool", tool_call_id: "c\($i)", content: .result}]] | add)
    + [{role: "assistant", content: .answer, reasoning_content: .think}, {role: "user", content: "next"}]' <<< "$row")
  curl -sf "localhost:$PORT/apply-template" -H 'Content-Type: application/json' \
    -d "$(jq -n --argjson m "$msgs" --argjson t "$TOOLS" '{messages: $m, tools: $t}')" | jq -j .prompt > "$W/got.$n" || fail render "row $n"
  awk -v n="$n" 'BEGIN{RS="<\\|endoftext\\|>\n"; ORS=""} NR==n {print}' "$W/train.txt" > "$W/want.$n"
  printf '<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>\n' >> "$W/want.$n"
  if cmp -s "$W/want.$n" "$W/got.$n"; then pass=$((pass + 1)); else
    echo "row $n differs: diff $W/want.$n $W/got.$n" >&2; diff "$W/want.$n" "$W/got.$n" | head -8 >&2 || true
  fi
done < "$W/rows.jsonl"
[ "$pass" -eq "$n" ] || fail parity "$pass of $n rows byte-equal"
echo "PASS template parity $pass/$n rows (cotfmt toolj == llama-server metis.jinja)"
