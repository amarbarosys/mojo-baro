## VERDICT

PASS. Native Anthropic Messages API support is implemented and verified on branch `lane/anthropic`. The full live Claude Code pilot also passed directly against the loopback endpoint with Qwythos-9B-v2.

Claude Code 2.1.323 completed Read, Edit, Bash, and one `mojo-lean` Skill invocation in the same session, ID `677dec8c-255b-45a5-b6de-d848169de515`. Read returned the original scratch line, Edit changed it, Bash printed the edited line, and Skill returned `Launching skill: mojo-lean`. All pilot files and transcripts are under the worktree `.work/`.

The served model was Qwythos-9B-v2 Q4_0, BARO bake `eeb082e`, YaRN x4, int8 KV, TMAX 65,536. The largest logged prompt was 47,536 tokens, leaving 18,000 tokens of context. The median measured generation rate across the pilot requests was 104.71 tok/s. The tracked `serve/pilot_anthropic.sh` remains a stub harness and was not used for this live receipt; the executed pilot commands and transcript receipts are listed in section C.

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
- Verdict: PASS.
- Worktree pilot drivers:
  - `.work/anthropic-full-65k-pilot.sh` for Read, Edit, and Bash.
  - `.work/anthropic-full-65k-skill-resume.sh` for the single Skill call, resumed on the same session ID.
  - Aggregate receipt: `.work/anthropic-full-65k-aggregate.txt`.
- Claude Code: version 2.1.323. Endpoint: `http://127.0.0.1:18765`. Same session ID across every tool transcript: `677dec8c-255b-45a5-b6de-d848169de515`.
- Model: Qwythos-9B-v2, Q4_0, BARO bake `eeb082e`; YaRN x4 enabled by the qwen35 engine; int8 KV; TMAX 65,536.
- GPU launch: both runs used `gpu-wait run --vram 16`; the 47k context fit check and the pilot completed without allocation errors.
- The Read, Edit, and Bash turns used Claude Code `--bare` with the matching built-in tool scoped for each turn. The Skill call resumed the same session without `--bare` so Claude Code could load and invoke `mojo-lean`.
- Scratch: `.work/anthropic-full-65k-scratch-20261113-r3.txt`. Final disk content: `pilot_status = "done"`.

| Tool | Outcome from transcript | Prompt tokens per server request | Decode tok/s per request | Median tok/s |
|---|---|---:|---:|---:|
| Read | Returned `pilot_status = "old"` | 1,542; 1,778 | 111.20; 110.22 | 110.71 |
| Edit | Replaced `old` with `done`; disk contents verified | 1,804; 2,051 | 110.19; 94.06 | 102.12 |
| Bash | Printed `pilot_status = "done"` | 2,432; 2,483 | 103.90; 104.71 | 104.30 |
| Skill | Invoked `mojo-lean`; result `Launching skill: mojo-lean` | 320; 45,274; 47,536 | 133.35; 81.94; 74.46 | 81.94 |

The largest prompt was 47,536 tokens at TMAX 65,536, leaving 18,000 context tokens. The median across all nine measured generations was 104.71 tok/s. Prompt counts and rates come from the server log's `input_tokens` and `tok/s_gen` fields. The full transcript files are `.work/anthropic-full-65k-{read,edit,bash,skill-resume}.jsonl`.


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
| Live 4-Tool Pilot Receipt | `.work/anthropic-full-65k-aggregate.txt` (PASS, Qwythos-9B-v2 Q4_0, 104.71 tok/s median) |
| Tracked Pilot Script | `serve/pilot_anthropic.sh` (stub harness; not used for the live receipt) |
| Git Branch | `lane/anthropic` |
