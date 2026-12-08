## VERDICT

PASS. Native Anthropic Messages API support is implemented and verified on branch `lane/anthropic`. The full live Claude Code pilot also passed directly against the loopback endpoint with Qwythos-9B-v2.

Claude Code 2.1.323 completed Read, Edit, Bash, and one `mojo-lean` Skill invocation in the same session, ID `402b248f-acf6-426c-b1f1-9481dfe4cac3`. Read returned the original scratch line, Edit changed it, Bash printed the edited line, and Skill returned `Launching skill: mojo-lean`. All pilot files and transcripts are under the worktree `.work/`.

The served model was Qwythos-9B-v2 Q4_0, BARO bake `eeb082e`, YaRN x4, int8 KV, TMAX 65,536. The largest logged prompt was 46,491 tokens, leaving 19,045 tokens of context. The median measured generation rate across the pilot requests was 107.43 tok/s. The committed `serve/pilot_anthropic.sh` ran this live pilot; see section C for per-tool outcomes and the prompt-size explanation.

---

## 1. Scope and Architecture

The implementation enables Claude Code and Anthropic SDK clients to talk directly to `mojo-baro` models:
- Routes in `serve/front/http.mojo`:
  - `POST /v1/messages`: Non-streaming and streaming SSE message completions.
  - `POST /v1/messages/count_tokens`: Exact token counting rendered through the model chat template.
  - `HEAD /api/hello`: Connectivity probe handshake required by Claude Code.
- Authentication: Accepts `x-api-key: <key>` and `Authorization: Bearer <key>`. Anthropic beta and version headers (`anthropic-version`, `anthropic-beta`) are accepted and parsed.
- Translation in `serve/front/anthropic.mojo`:
  - System prompt (string or content block array) maps to `role: "system"`.
  - Messages array (`user`, `assistant`) with content blocks (`text`, `tool_use`, `tool_result`, `thinking`, `redacted_thinking`).
  - Image blocks refused with HTTP 400 `invalid_request_error`.
  - Tool definitions and `tool_choice` modes (`auto`, `any`, `tool`, `none`).
  - Stop sequences mapped to model stop tokens and reverse-mapped to Anthropic `stop_reason: "stop_sequence"`.
  - Context window clamping: Claude Code requests `max_tokens: 128000` or `64000`. `api.mojo` clamps `max_tokens` to the remaining KV window (`tmax - len(prompt)`), while maintaining a 1024-token generation floor.
- Streaming SSE event machine:
  - `event: message_start` with message metadata and `input_tokens`.
  - `event: content_block_start` for text, thinking, and `tool_use` blocks.
  - `event: content_block_delta` emitting `text_delta`, `thinking_delta`, `signature_delta`, and `input_json_delta`.
  - `event: content_block_stop` with block index.
  - `event: message_delta` with final `stop_reason`, `stop_sequence`, and `output_tokens`.
  - `event: message_stop`.
  - `event: ping` keep-alive.
  - `event: error` for streaming errors.

---

## 2. Cited Reference Documentation

1. **Anthropic Official API Documentation (via crawl4ai):**
   - Messages API: `https://docs.anthropic.com/en/api/messages`
   - Messages Streaming: `https://docs.anthropic.com/en/api/messages-streaming`
   - Count Tokens: `https://docs.anthropic.com/en/api/messages-count-tokens`
   - Errors: `https://docs.anthropic.com/en/api/errors`
2. **Reference Implementation (`llama.cpp`):**
   - Commit: `31953bcf74ba489a8bbb0c936c5fcf24fcf9485c`
   - Source files: `tools/server/server-chat.cpp`, `tools/server/server-task.cpp`, `tools/server/tests/unit/test_compat_anthropic.py`
3. **Cross-Check with amarbaroHQ Proxy Lane:**
   - Architecture: `amarbaroHQ-lanes/proxy-subs/webstack/amarbaro-hq/app/proxy/anthropic_protocol.py`
   - Parity confirmed across SSE events, chunk deltas, and error formats.

---

## 3. Test Receipts and Verification

### A. Anthropic Unit and Socket Test Suite
- Command:
  `cd /home/mario/Projects/mojo/mojo-baro-lanes/anthropic && systemd-run --user --scope -p MemoryMax=4G -- .work/test_anthropic`
- Receipt:
  ```
  === Testing Anthropic Messages Front ===
  PASS 94/94
  ```
- Coverage:
  - `parse_messages`: User message, system string, system array, tools definition, tool choice modes, tool use and tool result roundtrip, thinking blocks, image refusal (400), empty messages rejection (400).
  - `count_tokens_response`: Accurate input token calculation.
  - `test_prompt_overflow`: Rejects prompts exceeding window floor, preserves 1024 generation tokens.
  - `message_response`: Non-streaming text and tool_use translation.
  - `streaming`: Full event lifecycle (`message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop`, `error`).
  - Socket tests: Real Bento server on loopback testing non-streaming, streaming SSE, count_tokens, auth headers (`x-api-key`, `Authorization: Bearer`), and error responses.
  - Oracle vectors: Table-driven validation across all vectors in `serve/front/testdata/anthropic-oracle.jsonl`.

### B. OpenAI Regression Gate
- Command:
  `cd /home/mario/Projects/mojo/mojo-baro-lanes/anthropic && systemd-run --user --scope -p MemoryMax=4G -- .work/test_http`
- Receipt:
  ```
  footprint: 1000 requests cost 100 ms CPU (client + server, one process); idle 2 s cost 0 ms CPU; RSS 17444 KB
  PASS 434/434
  ```
- Verification: 100% byte-identical behavior for existing `/v1/chat/completions`, `/v1/completions`, and `/health` routes.

### C. Claude Code 4-Tool Pilot Execution
- Verdict: PASS. The committed runner `serve/pilot_anthropic.sh` starts the live endpoint, checks health/count_tokens/SSE, then drives all four tool calls in one Claude Code session. Direct invocation submits through `gpu-wait run --vram 16 --mem 12 --timeout 900`.
- Claude Code: version 2.1.323, API model label `claude-sonnet-4-5`. Endpoint: `http://127.0.0.1:18765`. Session ID: `402b248f-acf6-426c-b1f1-9481dfe4cac3`.
- Served model: Qwythos-9B-v2, Q4_0, BARO bake `eeb082e`; YaRN x4; int8 KV; TMAX 65,536. Largest prompt: 46,491 tokens, leaving 19,045 tokens of context. Median measured generation rate across nine server generations: 107.43 tok/s.
- Runner configuration: `profiles/anthropic-pilot.toml` sets `BARO_TMAX=65536` and `BARO_KVQ=int8`; `serve/pilot_anthropic.sh` uses the prebuilt engine/pack by default and can invoke the profile build when they are absent. It writes transcripts, metrics, server logs, scratch file, and aggregate receipt under `.work/`.
- Tool outcomes and fresh metrics from `.work/anthropic-full-65k-aggregate.txt`:

| Tool | Transcript outcome | Prompt tokens per server request | Decode tok/s per request | Median tok/s |
|---|---|---:|---:|---:|
| Read | Returned `pilot_status = "old"` | 715; 954 | 114.29; 117.32 | 115.80 |
| Edit | Changed `old` to `done` | 918; 1,047 | 104.76; 113.00 | 108.88 |
| Bash | Printed `pilot_status = "done"` | 1,379; 1,425 | 103.33; 107.43 | 105.38 |
| Skill | Invoked `mojo-lean` exactly once; result `Launching skill: mojo-lean` | 320; 44,221; 46,491 | 129.51; 81.95; 74.15 | 81.95 |

**Why prompt sizes differ in the same session:** Read, Edit, and Bash each ran with `--bare` and an explicit single-tool allowlist (`--tools Read|Edit|Bash --allowedTools=...`). Their Claude Code `system init` records contain only that one built-in tool and no MCP servers. The Skill call resumed the same session ID without `--bare`, so normal SessionStart hooks and the configured MCP/tool schemas loaded; its `system init` lists the full configured tool set. This changed the prompt/tool context, despite the shared transcript/session ID. The Skill invocation emitted one short non-stream request (320 tokens, `max_tokens=20`) followed by two full-context streaming requests (44,221 and 46,491 tokens); the latter two are the skill turn's full prompts. The earlier hand-run receipt had the same mode split, with Read/Edit/Bash at 1.5–2.5k and Skill at 45–47k. These numbers are expected from the `--bare` versus normal-mode flags, not evidence that the model context window changed.
- Scratch file: `.work/anthropic-pilot-scratch.txt`. Final disk content: `pilot_status = "done"`.
- Runner verification asserts one matching tool call and result per turn, a single session ID, expected tool results, scratch contents, TMAX, and int8 KV. The aggregate receipt is generated from that run's server `input_tokens` and `tok/s_gen` log fields. Full transcripts are `.work/anthropic-pilot-{read,edit,bash,skill}.jsonl`.


---

## 4. Deliverables Summary

| Deliverable | Location |
|---|---|
| Wire Adapter | `serve/front/anthropic.mojo` |
| Routing & Clamping | `serve/front/http.mojo`, `serve/front/api.mojo` |
| Unit Test Suite | `serve/front/test_anthropic.mojo` (PASS 94/94) |
| Regression Test Suite | `serve/front/test_http.mojo` (PASS 434/434) |
| Golden Test Vectors | `serve/front/testdata/anthropic/` (12 JSON vectors + oracle jsonl) |
| Protocol Documentation | `serve/PROTOCOL.md` (Anthropic compatibility surface) |
| Live 4-Tool Pilot Receipt | `.work/anthropic-full-65k-aggregate.txt` (PASS, Qwythos-9B-v2 Q4_0, 107.43 tok/s median) |
| Tracked Pilot Script | `serve/pilot_anthropic.sh` (live four-tool pilot, self-submits through gpu-wait) |
| Pilot Profile | `profiles/anthropic-pilot.toml` (Qwythos Q4_0, int8 KV, TMAX 65,536) |
| Git Branch | `lane/anthropic` |
