# Engine <-> server protocol

`serve/engine.mojo` (qwen35, qwen35moe) and `serve/spark.mojo` (the dense
families: llama, qwen2, granite, spark2_5) are both single-request decoders
that speak this same line protocol under `BARO_SERVE=1`, sharing the
byte-scanner reader and request parser in `serve/serve_proto.mojo` rather
than each defining their own wire format. `serve/src` (`baro-serve`, Rust)
keeps one engine process alive (either binary, selected with `--engine`) and
turns HTTP requests into addressed engine lines. Device execution remains
one request at a time in this step. This file is the
contract between the two, and the seam where the process boundary is later
replaced by a C ABI. Not every optional field is acted on by every engine:
spark has no draft head (`spec` is parsed and ignored, `spec_k` in its
`ready` line is always `0`) and no prefix-checkpoint chain (`ckpt` is parsed
and ignored); `stop` and the required id/prompt/n fields are honored by
both.

## Process model

```
client --HTTP--> baro-serve --stdin JSON lines--> engine (BARO_SERVE=1)
                            <--stdout JSON lines--
```

- The server spawns `.work/engine` (`--engine`) with `BARO_SERVE=1` and
  `BARO_PACK=<pack>` (`--pack`), inheriting its own environment, so every
  other `BARO_*` knob (`BARO_SPEC`, `BARO_SPEC_K`, `BARO_MEGA`,
  `BARO_DRAFT_Q4`, ...) still reaches the engine.
- The engine loads the pack and allocates every buffer **once**, prints the
  ready line, then blocks on stdin.
- Device requests are strictly serial: the engine advances one request at a
  time. The server worker may write later addressed request lines before the
  current request's terminal line; HTTP requests wait in a bounded queue (64)
  and get `503` beyond it.
- Stdin EOF ends the engine: the request loop exits and the process
  returns 0. That is the clean shutdown; the server closes stdin on
  SIGINT and kills the child only if it has not exited after 30 s.
- `BARO_SERVE=0` (default) is the unchanged one-shot path: prompt from
  `BARO_PROMPT`/`<pack>/prompt-tokens.txt`, `GEN_N` tokens, `GENERATED:`
  line, draft receipt, exit. Every existing gate runs that path.

## A3(a) wire-admission delta

The A3(a) wire permits the server to write a second request line before the
first request has printed its terminal `done` or `error` line. The engine
still advances one request at a time in this item; this is admission and
addressing, not device batching. The engine keeps each accepted request's id,
and every `tok`, `done`, or `error` line carries that id so the server can
route output to the waiting HTTP response without dropping lines for another
request.

The old contract's strict-serial statement above therefore changes only at
the stdin/stdout boundary: HTTP work may be admitted ahead of completion,
while device execution remains serial until A3(c). A malformed line remains a
log/error and must not be mistaken for a request. The A3(a) gate records the
second request's admission before the first terminal line, then checks both
id streams to completion.

## Lines the engine prints (stdout)

One JSON object per line, no embedded newlines. Any line that does not
start with `{`, is not a JSON object, or fails the field checks below is a
**log line** and is forwarded to the server's stderr — never acted on.
The engine keeps printing its usual diagnostics (`pack loaded in`,
`tok/s_gen:`, `GENERATED:`, ...) between the JSON lines.

| line | when | fields |
|---|---|---|
| `{"ready":true,"tmax":128,"mrows":8,"kmax":8,"spec_k":2,"pack":"..."}` | once, after init | `tmax` = KV/token capacity: `len(prompt)+n <= tmax` or the request is rejected. `mrows` = prefill chunk, `kmax` = max draft width, `spec_k` = the draft width in effect (`spec-k.txt` / `BARO_SPEC_K`). |
| `{"id":ID,"tok":T}` | per generated token, in order | `T` is the token id chosen at the next position (greedy at `temperature` 0, sampled otherwise). In spec mode a verified window emits its accepted tokens plus the correction token together. |
| `{"id":ID,"done":true,"n":N,"prefill_s":..,"decode_s":..,"tok_s":..,"finish":"length"\|"stop"\|"cancelled"}` | after the last token | `n` = tokens actually generated (`<=` request `n`: less than requested when `finish` is `"stop"` or `"cancelled"`), `tok_s` = `(n-1)/decode_s` (0 when n<=1), matching the one-shot `tok/s_gen`. With spec: `"drafted"`, `"accepted"`, `"k"`. |
| `{"id":ID,"embed":[F,...]}` | once, only when the request carries `"embed":true`; after the first token line, before `done` | `H` floats: the post-final-norm hidden state of the LAST PROMPT TOKEN, L2-normalized on the engine side (P0a-e). The request runs with the head unfolded (as a sampled request does), because the folded head never writes that row; tokens are unchanged. Send `n:1`, `spec:false`. The spark engine and the multi-sequence path (`BARO_SEQS > 1`) answer an error line instead. Gate: `bench/p0ae-embed-gate.sh` (cosine against llama.cpp `--pooling last`). |
| `{"id":ID,"hidden":[F,...]}` | once after each generated token when the request carries `"hidden":true` | `H` raw f32 post-final-norm values for the hidden row that produced the preceding token. Dense/MoE engine only. The request uses the non-spec launch path. |
| `{"id":ID,"logits_topk":[{"id":T,"logit":F},...]}` | once after each generated token when the request carries `"logits_topk":K` | The top `K` raw pre-penalty logits, `1 <= K <= 20`, ordered by descending value. Dense/MoE engine and spark (spark: the row that produced the token, read after the token line's sync). Spark also takes `implants`, `implants_lo`, `implants_k`, `implants_scale`, `implants_layer` with `BARO_IMPLANTS=FILE`, and `BARO_CAPTURE=DIR` (field `x` only), as engine.mojo (mojo-neuron `docs/format-implants.md`, gate `scripts/spark-implants-check.sh`). |
| `{"id":ID,"error":"..."}` | instead of tokens | request rejected before any GPU work: bad JSON, missing/negative fields, empty prompt, `n < 1`, `len(prompt)+n > tmax`. The loop continues. |

`id` is echoed from the request. The engine parses `id` first, so an error
for an unparseable line carries `"id":0`.

### State words (2026-11-10)

Every terminal state has a word on the wire, so a client reads a field and never infers a state from
a hang, a log line or a number. All fields are additive: a reader that ignores them sees the old line.

| Line | Field | Values | Meaning |
|---|---|---|---|
| ready | `"tier"` | `off`, `page-cache`, `hot`, `pinned`, `pinned+zc`, `pinned+cpu`, each with an optional `+mmap` | expert-tier mode of this engine |
| ready | `"seqs"` | N | sequences this engine decodes at once |
| done | `"fail"` | N | megakernel fail word; non-zero = the tokens of this request are invalid (the front answers `502 engine_invalid_tokens`) |
| done | `"finish"` | adds `"error"` | the request ended on an engine error (KV pool exhausted, lens base missing); an `error` line with the same `id` came first |
| done | `"path"` | `mega`, `mega_win`, `spec`, `launch`, `pair`, `seqs` | decode path that ran |
| done | `"grammar"` | `none`, `wait`, `match`, `done` | grammar matcher phase at the end; with a grammar also `"gdraws"`, `"gaccepted"`, `"grejected"` |
| done | `"captured"` | N | positions written under `BARO_CAPTURE` |
| done | `"load_tier"` | `hot`, `file`, `ipc` | where the restored state came from |
| error | text | named reasons | unknown `latent_id`, fork on an empty chain, a prompt past the window after a prefix extension and a lens request without its base answer with an error line; the engine stays alive |

`grejected > 0` means a masked draw produced a token the grammar refused: a host/device desync, reported
by the front as the warning `grammar_rejected_tokens`. An idle or stale `{"cancel":ID}` is dropped with
the log line `cancel: id N is not decoding, dropped`; one parser serves every engine.

Exercised on the card 2026-11-15 (`bench/fsm-wire-gate.sh` probes, `bench/fsm-http-502-gate.sh`): a live non-zero `fail`
(test knob `BARO_TEST_FAILWORD=1` presets the fail word; real front answers 502 `engine_invalid_tokens`), KV pool
exhaustion mid-decode (`BARO_SEQS=3 BARO_KV_POOL=1`: error line then `finish:"error"`), `captured`, and the `grejected`
word on a served grammar. Still CPU only: a non-zero `grejected` count and the admission refusal `kv pool full` (429).

HTTP side (`baro-serve`): `/health` carries `engine_state` (`starting`, `idle`, `busy`, `dead`,
`stopping`) and per engine `{state, depth, reason}`; the port answers `503` with phase `starting` or
`warming` while the pack loads, and `503` with `"status":"engine_dead"` when no engine can take work, so
`curl -sf /health` succeeds only on a server that can serve (`baro-front` answers the same codes). The
router's probe reads this code, not the open port; an upstream with no `/health` route (404, 405) is judged
by its port. A dead engine in a pool is skipped. A client that drops its stream cancels its request. A stream that ends with no terminal
event is `502` (SSE: an error chunk before `[DONE]`). Turn, fork and chat responses carry `state_source`
(`none`, `explicit`, `created`, `auto`) and `tier_source`. The router's `/health` says `ok`, `degraded`,
`starting` or `down`.

## Lines the server writes (stdin)

```
{"id":ID,"prompt":[INT,...],"n":N,"spec":BOOL,"stop":[[INT,...],...],"ckpt":[INT,...]}\n
{"cancel":ID}\n
```

- `id`: unsigned integer, assigned by the server (monotonic, starts at 1).
- `prompt`: non-empty list of non-negative token ids, in order.
- `n`: tokens to generate, `>= 1` (an upper bound: `stop` or `cancel` can end
  generation sooner, see below).
- `spec`: optional; `true`/`false` selects MTP speculative decode for this
  request. Absent => the engine's `BARO_SPEC` default.
- `stop`: optional, default `[]`. A list of token-id sequences; once the
  tail of the tokens generated so far equals any of them, the engine stops
  (that sequence's tokens are still emitted as `tok` lines and counted in
  `n`) and reports `"finish":"stop"`. Checked once per decode window (not
  mid-window), and only synced back from the GPU when `stop` is non-empty --
  a request with no `stop` pays nothing for this. `serve/src/main.rs` builds
  `stop` from the tokenizer's own EOS-like ids (each a length-1 sequence)
  plus any caller `stop` string, tokenized.
- `ckpt`: optional, default `[]` (M1b role-boundary checkpoints). Token
  positions where `serve/prefix.mojo` should also take a prefix checkpoint,
  in addition to the periodic 1024-token grid and the prompt-end point.
  `serve/src/main.rs` sends, for a chat request, the token length after
  each message when the conversation so far is rendered with no generation
  prompt (`Text::role_boundaries`) -- a later turn's full prompt starts
  with exactly those same bytes, since history does not change, so these
  positions are restore points for it. Index 0 (by convention the system
  prompt) is saved pinned against eviction; every hint is saved as a
  role-boundary checkpoint, evicted only after every periodic-grid one. A
  hint that misses a real tokenization boundary wastes a checkpoint slot,
  never corrupts a restore -- `lookup` still requires the stored SHA-256
  hash (salted per pack, so two packs never share a checkpoint) to match.
- `temperature`/`top_p`/`top_k`/`min_p`/`seed`/`presence_penalty`/
  `frequency_penalty`: optional (C3 control block). Parsed into
  `SampleParams`. `temperature > 0` makes `serve/engine.mojo` draw with
  the device sampler (`kernels/sample.mojo`, `amar_sample_row`) inside the
  decode loop (M5 `8ddd477`), composed with speculation by the accept rule
  in `amar_spec_accept` (A1 `b3c0d90`, `bench/spec-sample-protocol.md`);
  `top_p`, `top_k`, `min_p` and `seed` apply there. The two penalties are
  parsed and carried but not acted on. `serve/sample_ref.mojo` is the host
  reference, matched against the device kernels. `serve/spark.mojo` parses
  the block and still decodes greedy. Absent, the request line is identical
  to before this field existed.
- `tool_re` / `tool_re0` (strings, regex in `grammar/regex.mojo` syntax):
  optional, written by `baro-serve` when the request has `tools`, no
  `response_format`, and a template wire it parses (`<function=` XML or JSON
  in `<tool_call>`). `serve/engine.mojo` (single and `BARO_SEQS>2` paths)
  scans the output for `<tool_call>` and then draws the text through the end
  of the tool name masked by `tool_re` (`\s*<function=(hold|turn)>`), so a
  call can only name a tool of the request; `tool_re0` (the name alone) is
  armed at the first draw for `tool_choice` "required". The matcher lets go
  once the name ends; arguments and plain text stay free. Tool requests run
  with spec and the megakernel off on the single path; on the seqs path the
  slot takes its own m = 1 step for the name tokens only. `serve/spark.mojo`
  ignores both fields.
- `schema` (a JSON Schema object) and `reasoning` (bool, default true):
  optional, written by `baro-serve` from `response_format` and
  `chat_template_kwargs.enable_thinking`. `serve/engine.mojo` compiles the
  schema into a grammar matcher (`serve/grammar_rt.mojo`, `grammar/`) and
  draws every generated token with `amar_sample_row_masked`, at any
  temperature (masked argmax at `temperature <= 0`). With `reasoning` true
  the mask starts after `</think>` appears in the output. The request runs
  with spec, the megakernel and truncation (`top_p`/`top_k`/`min_p`) off,
  stops with `"finish":"stop"` when the document is complete, and the
  engine logs `grammar masked draws: N accepted: N` per request
  (`bench/grammar-protocol.md`). Spark uses the same grammar runtime and masked sampler.
- `hidden`: optional bool for the HTTP completion routes. When true, the wire
  emits a raw hidden row after each generated token. `logits_topk`: optional
  integer from 1 to 20 for the same routes. The wire emits raw pre-penalty
  top-k logits after each generated token. These options force non-spec decode
  and are refused by `serve/spark.mojo`.
- `{"cancel":ID}`: a second line shape, written to the same stdin at any
  point while `ID` is decoding (the request line for the *next* id is never
  written before this one's `done` line, so a stray line mid-request can
  only be this). The engine polls for it once per decode window (`poll(0,
  POLLIN, timeout=0)`, never blocking, never touching the GPU queue); a
  match breaks the loop and the `done` line reports `"finish":"cancelled"`
  with `n` = tokens actually generated. A cancel for a request that is not
  the one currently decoding (already finished, or still queued on the
  server side) is silently dropped -- cancelling a queued request is not
  supported.

The engine's parser is a byte scanner, not a JSON library: keys must be
double-quoted, values must be plain integers / `true` / `false` / arrays of
the shapes above, and no other structure is interpreted. Extra keys are
ignored.

## Per-request state

Before each request the engine zeroes the conv/SSM slot rings, both KV
caches (trunk and draft) and the megakernel counters, and resets the
position to 0, so the request runs exactly as the one-shot path would.
Verified: three back-to-back requests (no-spec, spec, no-spec) on the q4
pack each reproduce `ref-tokens-64.txt` (`tools/test_server.sh`,
`.work/lane/gate1.log`).

## Multi-session engine (`BARO_SEQS=N`, N > 2, dense packs)

`baro-serve --parallel N [--kv-pool P]` starts the engine with `BARO_SEQS=N`, `BARO_KV_SHARE=1`
and `BARO_KV_POOL=P`; the engine must be built `-D BARO_SEQ_CAP>=N` (`-D BARO_SLOTS=2` keeps the
SSM ring at two entries per slot: 32 slots hold 3.2 GB of recurrent state instead of 14.5 GB). The
wire is unchanged: every request line is admitted at once, `tok`/`done`/`error` lines carry their
id, and lines of different ids interleave. Up to N requests hold a slot each; more wait in the
engine's pending list. Per loop the engine admits into free slots, runs every pending prefill
(`BARO_SEQS_PF=all`), then one decode step for every decoding slot in groups of up to 8 rows
(`serve/rows.mojo`). Each request restores the longest prefix checkpoint (its KV pages shared
read-only, the partial page copied, the SSM state copied into its slot), takes further pages one at
a time as it decodes, and frees them at `done`.

- Admission takes pages for the prompt plus `BARO_SEQS_RESERVE` (512) decode tokens. When they are not
  free while other requests run, the line waits in the engine's queue until pages free up (no
  checkpoint is evicted for it); with nothing else running the engine evicts checkpoints and, if that
  is not enough, answers `{"id":ID,"error":"kv pool full: ..."}` (`429`). `baro-serve --max-inflight Q`
  (64) is the hard bound: past Q requests waiting or running, a new one gets `429` before it reaches the
  engine. A slot that outgrows its reserve and cannot get its next page ends with
  `kv pool exhausted at pos N` (`502`).
- Served per slot: prompt, `n`, `stop`, `ckpt`, `temperature`/`top_p`/`top_k`/`min_p`/`seed`
  (device sampler per row, same seed and counter as the single-sequence path). Refused with an error
  line: `schema`, `embeds`, `embed`, `hidden`, `logits_topk`, `top_logprobs`, penalties, state
  save/load, control lines. No speculation, no megakernel.
- Identity: a request's ids equal the single-sequence engine's ids for the same prompt **and the same
  restore point** (`timings.cached`). A deeper restore (an identical earlier prompt left a prompt-end
  checkpoint) replays fewer rows through the kq WMMA prefill and can flip a near-tie, on either engine.
  Gate: `bench/ailab/` (`baseline.sh`, `parity.sh` keyed on state and restore point, `burst.sh`).

Streaming costs one host copy + synchronize per generated token on the
non-spec path (spec mode reuses the accept-window copies it already
makes): about 0.5% of tok/s_gen on the 5-token receipt prompt.

## HTTP surface (`baro-serve`)

| route | body | notes |
|---|---|---|
| `GET /health` | | `status`, `queue` (waiting+running), `tokenizer` (bool), `limits` (the ready line), `pack`, `agent` (`{"default": NAME or null, "host": bool, "sessions": N}`) |
| `GET /v1/models` | | one model, id = pack directory name |
| `POST /v1/completions` | `prompt` (string, or array of token ids), `max_tokens` (omitted: up to the window, TMAX minus prompt), `stream`, `spec` (extension), `stop` (string or array of strings), `temperature`/`top_p`/`top_k`/`min_p`/`seed`/`presence_penalty`/`frequency_penalty`/`logprobs`, plus `hidden` and `logits_topk` | response adds `choices[0].tokens`, `timings`, and requested top-level `hidden` or `logits_topk` arrays. In SSE, each latent row is a data chunk after its token chunk. |
| `POST /v1/chat/completions` | `messages`, `max_tokens`/`max_completion_tokens`, `stream`, `spec`, `stop`, the same C3 sampler and latent fields, `tools`, `chat_template_kwargs`, `response_format` | needs the tokenizer; template from `tokenizer-meta.json` (`chat_template`, Jinja via minijinja + pycompat) else ChatML. `tools` and `chat_template_kwargs` are passed to the template (A5 `0950c6f`); non-streaming output returns parsed `choices[0].message.tool_calls`, while SSE emits OpenAI-shaped function-name and argument fragments as the model's `<tool_call>` wire arrives. `response_format` `{"type":"json_schema","json_schema":{"schema":...}}` is enforced on dense/MoE and Spark engines. Latent rows follow the same SSE and non-streaming shapes. `serve/spark.mojo` engines refuse latent fields with 400. |
| `POST /v1/fork` | `prompt` (as `/v1/completions`), `branches`: array of `{max_tokens, spec, stop, sampler fields}` | runs the branches in order on one engine; branch 0 prefills and checkpoints the prompt, later branches restore it (B5 `a400c67`, `bench/fork-protocol.md`). Response `{"object":"fork","model","prompt_tokens","branches":[{index,id,text,tokens,finish_reason,usage,timings}]}`. |
| `POST /v1/cancel` | `{"id": "cmpl-7"}` / `{"id": "chatcmpl-7"}` (the response `id`, or the SSE `id` field of its first chunk -- read while the request is still streaming) | `{"cancelled": bool}`; `true` only if that request was the one actively decoding. A queued-but-not-started or already-finished id returns `false`. |
| `POST /tokenize` | `{"content": "...", "add_special": false}` | `{"tokens": [...]}` |
| `POST /detokenize` | `{"tokens": [...]}` | `{"content": "..."}` |
| `POST /v1/messages` | `messages`, `model`, `max_tokens`, `system`, `stream`, `stop_sequences`, `tools`, `tool_choice`, `temperature`, `top_p`, `thinking` | Anthropic Messages API. Translates request directly to the model chat template without an intermediate proxy. Returns an Anthropic message object or SSE event sequence. Auth accepts `x-api-key` and `Authorization: Bearer`. |
| `POST /v1/messages/count_tokens` | `messages`, `system`, `tools`, `tool_choice`, `thinking` | Returns token count of the rendered chat template: `{"input_tokens": N}`. |
| `POST /tool/crawl` | `{"url": "https://..."}` | The Baro phone app's page fetch, done by crawl4ai on this machine (`BARO_CRAWL4AI`, default `http://127.0.0.1:11235`; bearer token from `BARO_CRAWL4AI_TOKEN` or `CRAWL4AI_API_TOKEN`). Only http(s) URLs. Returns `{"text": markdown, "source": "crawl4ai"}`, at most 64 KB; 400 for a bad URL, 502 when crawl4ai fails. |
| `GET /brain/pull` | none | The Baro phone app's Agent-Brain folder (`BARO_BRAIN_DIR`, default `~/Brain/baro-agent`) as a zip of stored entries, each with its mtime in the 0x5455 extra field. An empty zip while the folder does not exist. Symlinks and files over 1 MB are left out. |
| `POST /brain/push` | zip body (stored entries) | The phone's merged folder. A new or identical file is written or skipped; a changed file is overwritten unless its own mtime is newer, then the pushed text is kept as `<file>.conflict-<YYYY-MM-DD>`. Returns `{"written", "conflicts", "unchanged"}`; 400 for compressed entries, a path that leaves the folder, or over 500 files / 1 MB each / 16 MB. |

### Ollama compatibility surface (P0a)

The Ollama routes share the existing `baro-serve` listener and model selected by
`--pack`; there is no second Ollama port.  The compatibility surface is:

| route | request and response contract |
|---|---|
| `GET /api/tags` | Returns one loaded model in Ollama's `models` array. |
| `GET /api/ps` | Returns the loaded model while its engine is alive, otherwise an empty `models` array. |
| `GET /api/version` | Returns the baro compatibility version. |
| `POST /api/show` | Accepts `model` or `name`; returns model metadata for the loaded pack. |
| `POST /api/pull` | Confirms the already loaded pack using Ollama NDJSON status frames. `stream:false` returns one success object. A different model returns `404`; importing or hot-swapping packs remains outside the server. |
| `POST /api/chat` | Accepts Ollama `messages`, `options`, and `stream`. The default stream is `true`; streamed responses are newline-delimited JSON. `stream: false` returns one final JSON object. |
| `POST /api/generate` | Accepts `prompt`, optional `system`, `raw`, `options`, and `stream`. The default stream is `true`; streamed responses are newline-delimited JSON. `stream: false` returns one final JSON object. |
| `POST /api/embeddings` | Accepts a string `prompt` or `input` and returns one Ollama-shaped embedding vector from the P0a-e wire. Arrays of strings are also accepted. Spark and `BARO_SEQS > 1` refusals return `501` with `embeddings_pending`. |
| `POST /v1/embeddings` | Accepts a string or array of strings in `input` and returns an OpenAI-shaped list of L2-normalized P0a-e vectors. `encoding_format`: `float` (default) or `base64` (little-endian f32 bytes). |

The supported Ollama `options` mapping is `num_predict` to maximum generated
tokens, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, and `stop` to the
existing sampler and stop fields. `repeat_penalty` and `num_ctx` are accepted
for client compatibility but are not applied. `images`, tools, and format are
accepted where present but are not implemented by this item. A client must not
infer that an accepted option took effect without a read-back contract.

Ollama stream chunks use `content-type: application/x-ndjson`, one JSON object
per line, and finish with `done: true`, counts, durations, and the generated
context. OpenAI routes continue to use SSE and are otherwise unchanged.
The HTTP embedding wrapper is gated by `bench/p0a-contract-gate.sh` gate 4.
The engine-vector parity gate remains `bench/p0ae-embed-gate.sh`: it compares
the last-prompt-token vector with llama.cpp `--pooling last`, checks the 4096
float dimension, normalization, determinism, identity with and without the
flag, and malformed-flag refusal.

`stream: true` returns SSE: one `data:` chunk per token (`text` delta and
`tokens: [id]`), a final chunk with `finish_reason` + `usage` + `timings`
(+ the full `tokens` list on completions), then `data: [DONE]`.

Errors are `{"error": {"message", "type", "code"}}` with the HTTP status:
`400` bad request (empty prompt, over-length, bad JSON), `503` no
tokenizer / queue full / engine gone, `502` engine error mid-request.

### Anthropic Messages compatibility surface

`baro-serve` implements the Anthropic Messages API natively on loopback to support Claude Code
and Anthropic SDK clients without an intermediate proxy.

#### Authentication and headers
Requests accept either `x-api-key: <key>` or `Authorization: Bearer <key>`. Anthropic version
headers (`anthropic-version`, `anthropic-beta`) are accepted and ignored.

#### Endpoints
- `POST /v1/messages`: Execute a completion or streaming turn.
- `POST /v1/messages/count_tokens`: Count input tokens for a prompt.

#### Wire translation
The adapter converts Anthropic format to the internal ChatML / Jinja chat template input:
- System prompt: `system` (string or array of text content blocks) maps to `role: system`.
- Messages: `messages` array of `{role, content}` objects.
- Content blocks:
  - `text`: Plain text payload.
  - `tool_use`: Translated to function call with `id`, `name`, and serialized JSON arguments.
  - `tool_result`: Translated to tool response with `tool_call_id` and string content.
  - `thinking`: Converted to `<think>...</think>` tags for reasoning models.
  - `image`: Refused immediately with HTTP 400 (`invalid_request_error`).
- Tool definitions: `tools` array with `name`, `description`, and JSON schema `input_schema`.
- Tool choice: `auto`, `any` (forced call), `tool` (named function), or `none`.
- Sampler fields: `max_tokens`, `temperature`, `top_p`, `stop_sequences`.

#### Non-streaming response
Returns `{"id": "msg_<id>", "type": "message", "role": "assistant", "model": "...", "content": [...], "stop_reason": "...", "stop_sequence": null, "usage": {"input_tokens": N, "output_tokens": N}}`.
- `stop_reason` values: `end_turn`, `max_tokens`, `tool_use`, `stop_sequence`.
- Content blocks contain `text`, `thinking` (with `signature: ""`), or `tool_use` objects.

#### Streaming SSE sequence
When `stream: true`, the server emits Anthropic SSE events:
1. `event: message_start` with initial message metadata and `input_tokens`.
2. `event: content_block_start` with block `index` and type (`text`, `thinking`, or `tool_use`).
3. `event: content_block_delta` with deltas: `text_delta`, `thinking_delta`, `signature_delta`, or `input_json_delta`.
4. `event: content_block_stop` with block `index`.
5. `event: message_delta` with final `stop_reason`, `stop_sequence`, and `output_tokens`.
6. `event: message_stop` with empty object `{}`.
7. Keepalive: `event: ping\ndata: {"type":"ping"}`.
8. Streaming error: `event: error\ndata: {"type":"error","error":{"type":"api_error","message":"..."}}`.

#### Token counting
`POST /v1/messages/count_tokens` applies the loaded tokenizer and chat template to the
rendered system prompt and message sequence, returning `{"input_tokens": N}`.

### Agent mode (`/v1/agent/*` and the `agent` request field)

Design: `docs/design/agent-lane.md` (sections 7 and 8). The server offers tools to the model, runs the calls itself,
loops until the model answers and reports each step. Tools are MCP servers named in a profile
(`BARO_AGENT_PROFILES`, default `./profiles/agent`, one `NAME.toml` each); baro-serve holds no tool code.

**Switch** on `POST /v1/chat/completions` and `/chat/completions`, first match wins: body field `agent` (`false`,
`true` = profile `default`, `"NAME"`, or `{"profile","session","max_steps","max_seconds"}`), then the model suffix
`ANY+agent` / `ANY+agent:NAME` (cut from `model` before it is used), then `BARO_AGENT=NAME`. `agent:false` turns every
other source off. A request with none of the three is the plain chat path, byte for byte (no `agent` object in the
answer). Agent mode skips the `BARO_NEURONS` loop. Unknown profile or no profile directory: 400 (the text names
`BARO_AGENT_PROFILES`); unknown `agent.session`: 404; a session already running a request: 409.

**Budget**: steps = the profile's `max_steps`, lowered by `agent.max_steps`, capped by `BARO_AGENT_MAX_STEPS` (24);
seconds the same with `BARO_AGENT_MAX_SECONDS` (900). At a limit, or after a cancel, the model gets one more turn
without tools and the note "Budget reached. Answer now from the results you have." (`stop` = `max_steps`,
`max_seconds`, `cancelled`). Result text per call is cut to the profile's `max_result_chars`, and to what is left of
`max_total_result_chars` for the run.

The window: tools and results grow the prompt every turn, so a request that asks for `max_tokens` near TMAX (16000 on
16384) cannot be honoured turn after turn. When the engine answers `exceed_context_size_error`, the turn is retried once
with `n_ctx - n_prompt_tokens - 16` (refused under 512) and the `turn_end` event carries the `max_tokens` used.

**Sessions.** A chat request without `agent.session` runs in an ephemeral session: tools of `open` servers with class
`read` only, no approver. `POST /v1/agent/sessions` makes a session that can hold grants and approve changing calls.

| route | body | answer |
|---|---|---|
| `GET /v1/agent/config` | | `{"default","host","profiles_dir","limits":{"max_steps","max_seconds"}}` |
| `GET /v1/agent/profiles` | | `[{"name","description","max_steps","max_seconds","servers":[{"name","grant","tools":[{"name","class"}]}]}]` read from the files, no server starts; a broken file is `{"name","error"}` |
| `POST /v1/agent/sessions` | `{"profile","grants":[SERVER,...]}` | `{"session","approval_key","profile","grants","expires_at"}` (`Cache-Control: no-store`); the key is shown once and never again |
| `GET /v1/agent/sessions/{id}` | | `{"session","profile","grants","state","pending":[approval],"used":{"steps","seconds"},"last_seq","created_at"}` |
| `DELETE /v1/agent/sessions/{id}` | | 204; stops the session's servers (process group), answers a waiting approval with `cancelled` |
| `GET /v1/agent/sessions/{id}/events?since=SEQ` | | SSE, `event: agent`, one event per `data:`; replays the audit file after `SEQ`, then live |
| `POST /v1/agent/sessions/{id}/approvals/{aid}` | `{"decision":"approve"\|"deny"}`, header `x-baro-approval-key` | 200 `{"id","decision"}`; 403 wrong key or not a plain loopback call; 404 unknown; 409 already resolved |
| `POST /v1/agent/sessions/{id}/cancel` | | `{"session","cancelled"}`; cancels the running request |
| `GET /v1/agent/sessions/{id}/audit?since=SEQ` | | `application/x-ndjson`, the audit lines |
| `GET /v1/agent/sessions/{id}/blobs/{bid}` | | the image a tool returned (`nosniff`; only `image/*` keep their type) |

Creating a session, deciding an approval, cancelling and deleting need all of: a loopback peer address, no
`x-forwarded-for`, `forwarded` or `via` header, `Host` and `Origin` (when sent) equal to this server's own loopback
address and port, and (for the two POSTs with a body) `content-type: application/json`. Any other call: 403. A session
with `grants` also needs `BARO_AGENT_HOST=1` (else 403); a grant must name a profile server with `grant = "session"`
(else 400). Sessions live in memory: a restart forgets them, the audit files stay. Session servers stop after 30 minutes
idle (they start again on the next run); a session expires after 12 hours.

**Chat answer.** Non-streaming: the final turn's `chat.completion`, `usage` summed over the turns, plus
`"agent": {"session","run","profile","stop","steps":[{"step","tool","class","args","status","ms","chars","truncated"}]}`.
`stop`: `answer`, `max_steps`, `max_seconds`, `cancelled`, `client_tools`, `error` (HTTP 502 with
`{"error":{...,"type":"agent_error"},"agent":{...}}`). Step numbers continue across the runs of one session
(`results/<step>.txt` names the same number). Streaming (`"stream": true`): `chat.completion.chunk` lines; every event
is a chunk with `"choices":[{"index":0,"delta":{}}]` and a top-level `"agent": EVENT` (a standard client ignores it);
the final answer follows as `delta.reasoning_content`, then `delta.content` (and `delta.tool_calls` for
`client_tools`), a finish chunk with `usage`, then `[DONE]`. Model turns run non-streaming inside the loop, so there
are no token chunks between events; keep-alive comments cover long tools and approvals. A client that hangs up cancels
the run.

**Client tools.** The request's own `tools` are offered next to the server's (a client tool with a server tool's name
is dropped). A turn that calls any client tool ends the run: the answer holds only the client calls
(`finish_reason: "tool_calls"`, `stop: "client_tools"`); server calls of that turn are not run and appear as
`skipped`.

**Events** (chat stream `agent` field, session SSE and `audit.jsonl` share one shape; every event has `seq`, `ts`
(ms), `session`, `run`, `type`). Strings are redacted (profile secrets, the approval key) before they are written or
sent.

| type | fields |
|---|---|
| `run_start` | `profile`, `tools:[{"name","class"}]`, `budget:{"max_steps","max_seconds"}` |
| `turn_start` / `turn_end` | `turn`; end adds `tool_calls`, `usage`, `ms` |
| `tool_call` | `step`, `id`, `tool`, `server`, `class`, `args` (the final args) |
| `approval_required` | `step`, `approval:{"id","tool","args","display","after_untrusted":[TOOL,...],"expires_at"}` (120 s) |
| `approval_resolved` | `id`, `decision`: `approve` `deny` `timeout` `cancelled` |
| `tool_result` | `step`, `id`, `status` (`ok` `error` `denied` `blocked` `timeout` `skipped`), `ms`, `chars`, `truncated`, `preview` (400 chars), `blobs:[{"id","mime","bytes"}]`; a repeated call adds `cached: true` |
| `guard` | `step`, `kind`, `detail`; kinds `self_approval` `url` `injection_marker` `unknown_tool` `duplicate`, plus `no_approver` and `server_unavailable` |
| `run_end` | `stop`, `steps`, `ms`, `usage` |

Audit: `$BARO_AGENT_DIR/sessions/<id>/audit.jsonl` (mode 0600), `results/<step>.txt` (the full fenced result),
`blobs/<id>` and `blobs/<id>.mime`; directories 0700.

**Rules the server enforces** (each has a `cargo test` in `serve/src/agent/tests.rs`): a class `mutate` call waits for
an approval of the exact final arguments and the approved object is the one sent; deny and timeout run nothing; an
approval needs the key given once to the session's creator; no tool result can approve (arguments that name this
server's `/v1/agent` routes or hold a secret or the key are `blocked`); a repeated call returns its earlier result;
ephemeral sessions never see class `mutate` or `session` servers; `session` servers need `BARO_AGENT_HOST=1` and a grant.
Every result is wrapped in `<tool_result tool="NAME" trust="untrusted">` with closing tags neutralised.

**Tool-call parsing.** Qwen XML and Hermes JSON answers parse as before. For a template that teaches another wire
(Spark `<tool_call>NAME<arg_key>`, Llama JSON), non-streaming `choices[0].message.tool_calls` now come from
`agentkit::toolwire`, only for names in the request's `tools`. Streaming requests on those wires still get no
`tool_calls` deltas outside agent mode (the streaming parser is unchanged); inside agent mode every turn is
non-streaming and parsed.
## Features lane: request fields, done words, routes (2026-12-02)

Contract: `docs/design/features-lane.md` section 3. Every field below is a member of `SamplerFields` in
`serve/src/main.rs` (one `sampling.<name>` setting each), validated by `feat::validate` (HTTP 400 naming the field),
forwarded through `SampleParams` with `skip_serializing_if`, so a request that sets none of them produces the
request line byte-for-byte as before.

### Request fields forwarded to the engine line

| HTTP field | Wire key and form | Range | Engine reading |
|---|---|---|---|
| `logit_bias` | `"logit_bias":[[id,bias],...]` (the OpenAI object `{"id":bias}` is converted) | <= 256 pairs, bias -100..100 | `parse_request` |
| `typical_p`, `top_n_sigma`, `dynatemp_range`, `dynatemp_exponent` | same name | (0,1], >= 0, >= 0, > 0 | `parse_request` |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | same name | >= 0, >= 1, >= 1, -1..4096, <= 16 strings of <= 16 bytes | `parse_request` |
| `xtc_probability`, `xtc_threshold` | same name | 0..1, 0..0.5 | `parse_request` |
| `psv_scale`, `psv_seed`, `fuse_mode` (4 = vote) | same name | >= 0, u64, 0..4 | `parse_request` |
| `dola_layer`, `dola_alpha`, `dola_beta` | same name | -1.., >= 0, (0,1) | `parse_request` |
| `regex` (alias `guided_regex`) | `"regex":"..."` | 1..4096 bytes, not with `response_format` | raw line |
| `jump_forward`, `draft`, `priority` | same name (hints, never refused) | bool, `auto\|mtp\|ngram\|suffix\|off`, 0..9 | raw line |
| `think_budget`, `think_entropy`, `think_entropy_run` | same name, plus front-computed `think_end`, `think_close` (ids of `</think>` and `</think>\n\n`) and `reasoning` | >= 0, >= 0, 1..1024 | raw line |
| `lora` | `"lora":[["name",scale],...]` (the front accepts `"name"`, `["a","b"]`, `[{"name","scale"}]`) | 1..4 adapters, scale -4..4, names listed in `/props.lora` | raw line (spark) |

`reasoning` is sent whenever a think field is set (before: only with a schema); it follows
`chat_template_kwargs.enable_thinking`. `/props` carries `lora`, the adapter names of the engine's ready line.

### Front-only fields (never forwarded)

| Field | Range | Effect |
|---|---|---|
| `n` | 1..`BARO_MAX_N` | `n` choices: `n` engine requests with seeds `seed + i` (random base when `seed` is absent); `usage` is summed over the rows, each choice carries its `timings`; with `stream` the rows run to the end and the merged choices go out as one SSE burst, every chunk carrying its `index` |
| `best_of` | n..`BARO_MAX_N` | generate `best_of`, keep the `n` with the best mean token logprob (`baro.best_of`); needs a single-session engine, else 400 `best_of_needs_single_session` |
| `sc_n`, `sc_extract` | 0 or 2..`BARO_MAX_N`; `last_line`, `last_number`, `boxed`, `regex:<prefix>(<\d+\|.+\|\w+\|\S+\|[class]+>)<suffix>` | self-consistency: `sc_n` rows, the answer of each (`sc_extract` on the content after the think split) is voted, the reply is the first row with the winning answer plus `baro.self_consistency = {n, winner, agreement, rule, votes:[{answer,count}], answers}`; needs `temperature` > 0 |
| `cascade`, `cascade_threshold`, `cascade_span` | bool; 0..1; 1..64 | token cascade over the `--cascade-engine` pair (default threshold 0.5, span 8); `timings.cascade = {small_tokens, big_tokens, switches, threshold, span}`; not with `response_format`, `regex` or `checkpoint`; a request without a cascade engine gets 400 |

### Done words copied into `timings`

`shape`, `dola`, `psv`, `draft_src`, `gforced`, `think_tokens`, `think_forced`, `preempted`, `lora`, `evicted`,
`kv_kept`: `DoneStats.ext` holds exactly these keys when the engine's done line has them; `stats_json` copies them.

### Energy in `timings` (item 18)

`energy_src` (`amdgpu-hwmon` or `none`), `energy_j`, `j_per_token` (energy over completion tokens), `watts_avg`,
`energy_shared` (most requests of this server in flight at once), `cpu_energy_j` (RAPL package, whole package, not
divided). The board reading includes every other GPU job on the card, so with other jobs running the figure is the
whole board divided by this server's requests in flight. An unreadable sensor gives `energy_src: "none"` and no
number. `usage.prompt_tokens_details.cached_tokens` sits beside `usage.baro.cached_tokens`.

### Routes

| Route | Contract |
|---|---|
| `POST /v1/files` | multipart, `purpose=batch`, field `file` (<= 200 MB) -> `{id:"file-<16hex>",bytes,filename}` |
| `GET /v1/files/{id}/content` | the stored file |
| `POST /v1/batches` | `{input_file_id, endpoint, completion_window}` -> batch object (`status` validating, in_progress, completed, failed, cancelling, cancelled; `request_counts`; `output_file_id`; `error_file_id`) |
| `GET /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel` | list, read, cancel |
| `POST /v1/batch` | raw JSONL body: upload + create in one call |
| `POST /v1/rerank`, `POST /rerank` | `{model?, query, documents:[string\|{text}], top_n?, return_documents?}` -> `{model, results:[{index, relevance_score, document?}], usage}`; bge-small cosine mapped to [0,1]; 503 with the build hint when the embed sidecar is missing; 501 when `BARO_RERANK_MODEL` is set (cross-encoder not built) |

Batch input line: `{"custom_id","method":"POST","url":"/v1/chat/completions"|"/v1/completions","body":{...}}`.
Output line: `{"id","custom_id","response":{"status_code","request_id","body"},"error"}`. A line that is not a runnable
request (not JSON, no `custom_id`, a `url` outside the two endpoints, a duplicate id) goes to the error file as
`{"id","custom_id","response":null,"error":{"code","message"}}`. A batch runs `BARO_BATCH_CONC` requests in flight (default
the engine's capacity), longest prompt first, each at `priority: 0`; a result line is appended only when the request is
complete, and a restart resumes an unfinished batch from the `custom_id`s already written.

### Environment (server)

`BARO_DISK_CACHE` (0), `BARO_DISK_CACHE_MIN` (1024), `BARO_DISK_CACHE_TTL_S` (604800), `BARO_DISK_CACHE_EVERY_S` (60),
`BARO_ENERGY` (1), `BARO_POWER_PATH` (auto), `BARO_POWER_MS` (100), `BARO_BATCH_DIR` (`$HOME/.cache/baro/batch`),
`BARO_BATCH_CONC` (engine capacity), `BARO_RERANK_MODEL` (unset), `BARO_CORS_ORIGINS` (unset; also `--cors-origin`),
`BARO_CASCADE_ENGINE` and `BARO_CASCADE_PACK` (unset; also `--cascade-engine`, `--cascade-pack`), `BARO_MAX_N` (8).
With `BARO_DISK_CACHE=1` the checkpoint directory defaults to `$HOME/.cache/baro/prefix/<first 16 hex of the pack
identity>/` (when `BARO_CKPT_DIR` is unset), the disk cap to 20 GiB (when `BARO_CKPT_DISK_BYTES` is unset) and the entry
cap to 64 (when `BARO_CKPT_API` is unset).

### Events of the web app (`serve/web/app.js`)

`baro:request` (detail `{body}`, listeners may add request fields), `baro:chunk` (`{obj, bubble}` per SSE object),
`baro:done` (`{bubble, text, timings, usage}`), and `window.baroApp = {settings, send}`; the Lab panels under
`serve/web/feat/` use them.

## P3a speech input

`POST /v1/audio/transcriptions` accepts an OpenAI-compatible multipart form. The required
`file` part is an audio file; `model`, `language`, and `response_format` are optional fields.
The server accepts `response_format=text` and returns the transcript as plain text, or
`response_format=json` and returns `{"text":"..."}`. The default model is the coordinator's
large Whisper model, and the default language is `en`.

The first request starts one `whisper-server` sidecar on loopback with the selected model,
English language, beam size 5, 8 threads, and GPU enabled when the gate admits it. The server
proxies the file to the sidecar's `/inference` endpoint, waits for the JSON result, and forwards
only the requested response shape. The sidecar stops after the idle timeout and is restarted for
the next request. It never starts an LLM engine for an audio-only gate.

The sidecar's effective model path, language, beam size, thread count, device, and listening
address are logged before the first transcription and copied into the gate receipt. A malformed
multipart request is `400`; a sidecar start or request failure is `502`; an unavailable model or
sidecar capacity failure is `503`. The fixed P3a fixture gate compares the normalized `text`
field or plain response byte for byte against the same `whisper-cli` model and settings.

## P3b speech output

`POST /v1/audio/speech` accepts JSON `input`, optional `model` and `voice`, `response_format` set
to `wav`, and `speed` set to `1`. It runs the configured TTS command with arguments
`TEXT VOICE OUTPUT_WAV`, defaulting to the local Piper runner, and returns `audio/wav`.

### Tokenizer files (owned by the tokenizer lane)

`<pack>/tokenizer.json` (HF `tokenizers` format; loaded with the Rust
`tokenizers` crate, oniguruma regex backend) and, optionally,
`<pack>/tokenizer-meta.json` with `chat_template` (string),
`bos_token_id`/`eos_token_id` (or `bos_id`/`eos_id`), `bos_token`/
`eos_token` (strings), `add_bos` (bool). Stop ids = `eos_token_id` plus
`<|im_end|>` / `<|endoftext|>` when the vocabulary has them. Without
`tokenizer.json` the server starts anyway and the text endpoints return
`503`; `--tokenizer PATH` points at a file elsewhere. `--chat-template-file
PATH` overrides the pack's `tokenizer-meta.json` template for this process.
The file is UTF-8 raw Jinja. It is validated at startup and receives the same
render context as an embedded template. Without the flag, the embedded
template and then the existing ChatML fallback are unchanged.

## The C-ABI seam

Everything above the engine is written against three operations, and the
process boundary is the only thing the line protocol adds:

| stdin/stdout today | C ABI later |
|---|---|
| spawn + `ready` line | `baro_engine_t* baro_open(const char* pack)` returning the same limits struct |
| request line | `int baro_generate(baro_engine_t*, const uint32_t* prompt, size_t n_prompt, uint32_t n, bool spec, baro_token_cb cb, void* user)` — `cb(user, token)` per token, return = done stats or a negative error code |
| stdin EOF | `void baro_close(baro_engine_t*)` |

`serve/src/engine.rs` is the only file that knows about the child
process; `Engine::submit` / `Event` are the interface the handlers use and
would be re-implemented over the ABI (one worker task still serialises
calls, since the engine stays single-request). `serve/src/protocol.rs`
(the line parser and its tests) is the part that disappears. Rust must
bind Mojo's exported C symbols only — never the C++ hipBLASLt shim
(`docs/BASELINE.md`, "Layers").

## xfuse: hidden dump, soft prefix and the fuse coordinator

Source of truth: `docs/design/xfuse.md` (sections 3 to 5). Coordinator code: `serve/src/fuse.rs`.

### Engine request fields (stdin) and the `hid` line (stdout)

| key | type | meaning |
|---|---|---|
| `hidden_layer` | int | L, `0 <= L < N_LAYERS`: rows are the residual stream after block L (llama.cpp `l_out-L`), not the post-final-norm row of `hidden` |
| `hidden_file` | string | absolute output path of the `.bhid`; required with `hidden_layer` |
| `hidden_from` | int | first position written, default 0; rows are positions `hidden_from .. n_prompt + n_generated - 2` |
| `embeds_pad` | int | spark engines: the token id whose runs in the prompt take one `embeds` file each, in order |

Every key is absent unless set, so a request without them is the same bytes as before xfuse. The engine must run with
`BARO_HID=1` for `hidden_layer`; without it the answer is the error line `hidden_layer needs the engine started with
BARO_HID=1`. An engine built before xfuse ignores unknown keys (see above), so the coordinator requires the `hid` line.

```
{"id":ID,"hid":{"rows":N,"layer":L,"file":"/abs/path.bhid"}}
```

Printed once, after the file is complete (written as `<file>.tmp`, then renamed), before `done`. It does not end the
request. `baro-serve` parses it as `EngineMsg::Hid` and hands it on as `Event::Hid`; a `hid` line with a missing or
negative field is a log line.

Files (little endian):

- `.bhid`: `"BHID"`, u32 version 1, u32 n_rows, u32 n_embd, u32 layer, u32 pos0, u32 n_prompt, u32 flags (bit 0 = a row
  came from a batched prefill chunk), then `i32 tok[n_rows]` (-1 for a soft row), then `f32 rows[n_rows][n_embd]`.
  Size is exactly `32 + 4n + 4nH`; a reader refuses any other size.
- `.bemb` (soft prefix, read by the vision path and by spark `embeds`): `"BEMB"`, u32 version 1, u32 n_tok, u32 n_embd,
  u32 n_pos, `i32 (t,x,y)[n_tok]`, then `f32 rows[n_tok][n_embd]`. Size is `20 + 12n + 4nH`. A fuse soft prefix is a
  text-like run: `(t,x,y) = (j,j,j)`, `n_pos = n_tok`.
- spans (text, two lines): `m <cumulative end byte of each .bhid row's token>` and `s <cumulative end byte of each
  speaker token of the same text>`; written by the coordinator, read by `xbridge apply`.

### Fuse routes

`baro-serve --fuse-dir DIR` turns them on (`DIR` = `profiles/fuse`: `members/<id>.toml` plus the shipped presets);
`--fuse-only` additionally starts no engine of its own. Without `--fuse-dir` every route below answers 404
`fuse_disabled` and `/v1/models` is unchanged. Env: `BARO_FUSE_USER_DIR` (writable presets, default
`~/.config/baro/fuse`), `BARO_FUSE_RUN_DIR` (run files, default `.work/xfuse/run`), `BARO_XBRIDGE` (the bridge tool
binary). Errors keep the `{"error":{"message","type","code"}}` shape; `type` is the fuse word, extra fields sit beside it.

| route | answer |
|---|---|
| `GET /v1/models` | the existing list plus `{"id":"fuse:<name>",...,"owned_by":"mojo-baro-fuse"}` per valid preset |
| `GET /v1/fuse/members` | the `[member]` tables as JSON plus `"available"` (engine file and pack directory exist) |
| `GET /v1/fuse/presets` | presets as JSON (`members`, `source` shipped or user, `badge`, `measured`, `arm_sha`) and `"loaded"` |
| `PUT /v1/fuse/presets/{name}` | save a user preset (400 `fuse_invalid` with `key`; 400 `fuse_measured_not_writable` for a non-null `measured`; 409 `fuse_preset_readonly` for a shipped name) |
| `DELETE /v1/fuse/presets/{name}` | 200 `{"deleted":true}`; 409 for a shipped name; 404 |
| `POST /v1/fuse/load` `{"preset":N}` | start the speaker and every resident member; status |
| `POST /v1/fuse/unload` | stop every fuse engine; status |
| `GET /v1/fuse/status` | `loaded`, per engine `member role state pid tmax kv vram_mb gtt_mb`, card `vram` |
| `POST /v1/chat/completions` | `model: "fuse:<name>"`; loads the preset when needed |

Refusals at load: 503 `fuse_vram_insufficient` (`need_mb`, `free_mb`, `member`: start only if `need + 1024 <= free`),
409 `fuse_window_under_floor` (ready `tmax < 16384`, engine stopped again), 503 `fuse_vram_gtt_spill` (GTT use grew by
more than 256 MiB), 409 `fuse_bridge_missing` (channel latent or both without a readable bridge), 409
`fuse_member_unavailable`, 502 `fuse_engine_start`. At chat: 409 `fuse_hid_not_loaded`, 503 `fuse_xbridge_missing`,
502 `fuse_hid_missing` (no `hid` line, or no file), 502 `fuse_hid_mismatch`, 502 `fuse_bridge_failed`, 500
`fuse_soft_pad_mismatch`, 502 `fuse_member_failed`, 502 `fuse_speaker_failed`.

A chat body may carry only `model messages stream max_tokens max_completion_tokens temperature top_p top_k min_p seed
stop fuse`; any other field is a 400. `fuse` is `{"arm": "preset"|"speaker_alone"|"text"|"latent"|"both",
"embeds_override": {"<member id>": "/abs/x.bemb"}, "keep": false}`. SSE: member activity arrives first as chunks with
empty `choices` and a `fuse` object (`member`, `phase` start|think|answer|bridge|done, `delta`); the speaker's tokens
follow as ordinary chat chunks; the last chunk and the non-streaming response carry `fuse` (`preset arm channel badge
arm_sha members[] speaker vram`). The notes share the speaker's window with its answer: a `max_tokens` larger than
the room left (`tmax` minus the speaker prompt) is cut to that room, and `speaker.max_tokens_asked` and
`speaker.max_tokens` say so (members carry `max_tokens` as well). Every number in it is read back (ready line, done line, sysfs, fdinfo); `kv` is
`"unreported"` when the engine's ready line has no `kv` key (spark engines).

## Verifying

```
tools/test_server.sh [OUTDIR]      # builds, then: clippy, cargo test, /health,
                                   # completion == ref-tokens-64, SSE == ref,
                                   # 2 queued == ref, 400 on over-length, SIGINT shutdown
```

Runs under `gpu-wait` by itself. Receipts land in `OUTDIR/SUMMARY.txt`
(default `.work/server-test/`).
