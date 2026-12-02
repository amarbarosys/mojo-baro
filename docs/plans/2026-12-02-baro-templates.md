# Every imported model ships a mojo-baro chat template and system prompt (2026-12-02)

Ask (Mario, 2026-12-02): every imported model comes up with a chat template and a system prompt made for
mojo-baro, to maximise parity with the engine. Runs after lane-agent (tool-call wires per family in
`agentkit`) and lane-features merge.

## Keep the trained format, add the engine's contract

A model answers best in the token format it was trained on. So the mojo-baro template keeps the vendor's
role tokens, thinking tags and tool-call format byte for byte, and adds only what the engine needs:

```
vendor template (GGUF tokenizer.chat_template)
   | 1. render check: minja == jinja2 on the fixed conversation set (tools/template-equiv.sh)
   | 2. fix minja-incompatible constructs, nothing else
   | 3. tool schemas rendered in the family's trained tool format (agentkit wire: Qwen XML, Hermes JSON, Llama JSON, ...)
   | 4. thinking switch + thinking budget wired to the request fields
   v
baro.chat_template   +   baro.system_prompt (engine contract: window size, tool protocol, data-not-instructions rule, thinking budget)
   written into the bake by tools/bake.sh, shown and editable in the GUI per model
```

| # | item | done when | size |
|---|---|---|---|
| T1 | `tools/baro-template`: builds `baro.chat_template` from the vendor template per family, steps 1-4 above; refuses a family it has no wire for and names it | Ornith-9B, Qwythos-9B, Llama-3.1-8B, Llama-3.2-1B, Qwen3-8B, Gemma-4-E2B each get a template, or a named refusal | M |
| T2 | `baro.system_prompt` per family from one source file `profiles/system/<family>.md` with engine facts filled at bake time (window from pack-fit, tools list, budget) | prompt in the bake read back with gguf-kv | S |
| T3 | bake + import: `tools/bake.sh` and the model-import pipeline write both keys; `tools/baro serve` uses them unless `--chat-template-file` is given; the self-describing bake check covers them | bake a model, serve it, `/props` shows template sha and prompt sha | S |
| T4 | gates, bars frozen by commit before the run: render equality on the conversation set (tools, multi-turn, thinking on/off, system on/off); tool round trip (model emits a call, agentkit parses, result renders back) on every family; quality: vendor template vs baro template on the lane-agent tool-use eval + 20 chat prompts, teacher-forced agreement on plain chat (no tools, no system) = 100% since the bytes must match there | receipts in `exchange/receipts/templates/`; a family that loses on the eval keeps the vendor template and the report says so | M |
| T5 | retro-fit: re-bake every model in `~/Models` that serves today (bakes reflink their vendor file, so cheap); GUI shows template + system prompt per model with a diff against the vendor template | every served model's `/props` shows the baro keys | S |

## Rules

Confirm by hand, then script, then run, then read the result; never guess a template: read each GGUF's
`tokenizer.chat_template`; name the readers before changing a bake (packs keyed by sha, `sha-cache.tsv`,
running servers, lane fixtures); a dry run that stopped before a step proves nothing about that step.
No run under 16K. A template that changes plain-chat bytes is a model change and needs the agreement gate.
