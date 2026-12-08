# fable-steps (--arg m MODEL_PREFIX): one transcript (jq -s) -> one row per fable tool call:
# {id, task (last human text), prev (last 2 calls), obs (last tool result), want {tool, key}, reply (fable text before the call)}
def clip(n): if length > n then .[:n] + " ..." else . end;
def key: if .name == "Bash" then (.input.command // "" | split(" ")[0])
  elif (.input.file_path? // null) then (.input.file_path | split("/") | last)
  elif (.input.pattern? // null) then .input.pattern else (.input | tostring | clip(40)) end;
def short: "\(.name)(\(.input | tostring | clip(120)))";
reduce .[] as $e ({task: null, prev: [], obs: "", say: "", rows: [], n: 0};
  if $e.type == "user" and ($e.message.content | type) == "string" then .task = ($e.message.content | clip(800))
  elif $e.type == "user" then
    ([$e.message.content[]? | select(.type == "text") | .text] | join("\n")) as $t
    | ([$e.message.content[]? | select(.type == "tool_result") | .content | if type == "array" then map(.text? // "") | join("") else tostring end] | join("\n")) as $r
    | (if ($t | length) > 0 and ($r | length) == 0 then .task = ($t | clip(800)) else . end)
    | (if ($r | length) > 0 then .obs = ($r | clip(400)) else . end)
  elif $e.type == "assistant" and (($e.message.model // "") | startswith($m)) then
    ([$e.message.content[]? | select(.type == "text") | .text] | join("\n") | clip(600)) as $t | (if ($t | length) > 0 then .say = $t else . end)
    | reduce ($e.message.content[]? | select(.type == "tool_use")) as $c (.;
        if .task then .rows += [{id: "\($e.sessionId // "s")-\(.n)", task, prev: .prev[-2:], obs, reply: .say,
          want: {tool: $c.name, key: ($c | key)}, call: ($c | short),
          args: ($c.input | if type == "object" then map_values(if type == "string" then clip(400) else . end) else {} end)}] | .n += 1 else . end
        | .prev += [$c | short] | .say = "")
  else . end) | .rows[]
