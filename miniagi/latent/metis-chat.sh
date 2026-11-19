#!/usr/bin/env bash
# metis-chat: chat harness for a Metis GGUF through llama-server (CPU by default), with the training system prompt and the
# calc tool loop. The system prompt and the calc tool schema are the ones cotfmt.mojo trained on: change them together.
#   metis-chat MODEL.gguf                      interactive (empty line quits)
#   metis-chat MODEL.gguf --ask "QUESTION"     one question, prints the final answer (and every tool call on stderr)
# Env: PORT (8791), NGL (0 = CPU; GPU only with a free card), MAXTOK (256), TEMP (0 = greedy), LLAMA_BIN.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
M=${1:?MODEL.gguf}; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
LB=${LLAMA_BIN:-$HOME/Models/llama.cpp/build/bin}; CALC=$R/.work/calc
PORT=${PORT:-8791}; NGL=${NGL:-0}; MAXTOK=${MAXTOK:-256}; TEMP=${TEMP:-0}
[ -x "$CALC" ] || fail calc "$CALC missing (mojo build miniagi/latent/calccli.mojo -I miniagi/latent -o .work/calc)"
if [ "${COMPACT:-1}" = 1 ]; then  # models trained with METIS_COMPACT=1 cotfmt data and exported with metis.jinja
  SYS='You are Metis. Think in <think></think>, then answer.'
  TOOLS='[{"type": "function", "function": {"name": "calc", "description": "arithmetic.", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}}]'
else                               # models trained on the original Qwen3-style system turn
  SYS='You are Metis, a small reasoning model. Think step by step inside <think></think>, then give the final answer.'
  TOOLS='[{"type": "function", "function": {"name": "calc", "description": "Evaluate an arithmetic expression (+ - * / parentheses, decimals).", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}}]'
fi
LOG=$R/.work/metis-chat-server.log
LD_LIBRARY_PATH=$LB "$LB/llama-server" -m "$M" --jinja -ngl "$NGL" --port "$PORT" -c 0 > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "localhost:$PORT/health" > /dev/null 2>&1 && break; sleep 0.5; done
curl -sf "localhost:$PORT/health" > /dev/null || fail server "llama-server did not come up (see $LOG)"

MSGS=$(jq -n --arg s "$SYS" '[{role: "system", content: $s}]')
turn() {  # $1 user text -> prints the final answer; runs up to 8 tool calls
  MSGS=$(jq --arg u "$1" '. + [{role: "user", content: $u}]' <<< "$MSGS")
  for _ in $(seq 8); do
    local req resp msg
    req=$(jq -n --argjson m "$MSGS" --argjson t "$TOOLS" --argjson n "$MAXTOK" --argjson T "$TEMP" '{messages: $m, tools: $t, max_tokens: $n, temperature: $T}')
    resp=$(curl -sf "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$req") || fail request "server error (see $LOG)"
    msg=$(jq '.choices[0].message' <<< "$resp")
    MSGS=$(jq --argjson a "$msg" '. + [$a]' <<< "$MSGS")
    local n; n=$(jq '.tool_calls | length // 0' <<< "$msg")
    if [ "$n" -eq 0 ]; then jq -r '.content // ""' <<< "$msg"; return; fi
    for i in $(seq 0 $((n - 1))); do
      local id expr val
      id=$(jq -r ".tool_calls[$i].id // \"call$i\"" <<< "$msg")
      expr=$(jq -r ".tool_calls[$i].function.arguments | (if type == \"string\" then (fromjson? // {expr: .}) else . end) | (.expr? // \"\") | tostring" <<< "$msg")
      val=$("$CALC" "$expr" 2>/dev/null || echo error)
      echo "[calc] $expr = $val" >&2
      MSGS=$(jq --arg id "$id" --arg v "$val" '. + [{role: "tool", tool_call_id: $id, content: $v}]' <<< "$MSGS")
    done
  done
  echo "(stopped after 8 tool calls)"
}
if [ "${1:-}" = "--ask" ]; then turn "${2:?QUESTION}"; exit 0; fi
while IFS= read -r -p "you> " q; do [ -z "$q" ] && break; echo "metis> $(turn "$q")"; done
