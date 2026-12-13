# xfuse: cross-family fusion, interface spec (2026-12-02)

Plan: `docs/plans/2026-12-02-cross-family-fusion.md`. This file is the contract for five parallel builders
(X0 coordinator, X1 GUI, X2 engine.mojo dump, X2b spark/gemma4 dump + embeds, X3 trainer + X5 prereg).
A builder reads this file plus its brief and needs nothing else. Line numbers are of commit `652dcfd`.

First pair: speaker Ornith-1.5-9B (qwen35, `serve/engine.mojo`), member Llama-3.1-8B-Instruct (llama,
`serve/spark.mojo`). Third member: Forge-1 Gemma-4-E2B, which runs `serve/gemma4.mojo`, not spark
(`tools/model-id.py:59` SPARK_ARCHES has no gemma; `serve/gemma4.mojo:1`).

## 0. Decisions and their reasons

| # | decision | reason (receipt) |
|---|---|---|
| D1 | The coordinator runs inside `baro-serve` as `serve/src/fuse.rs`; it spawns member engines directly with `Engine::spawn` and one `Text` per member. No child baro-serve, no router hop. | `Engine::spawn(engine, pack, env)` already takes any engine binary and reads the ready line (`serve/src/engine.rs:154-212`); `Text::load` takes any tokenizer and template (`serve/src/text.rs:162`). `App` holds one pool and one tokenizer (`serve/src/main.rs:57-75`), so fuse state is a new optional field, not a refactor. The router (`serve/src/bin/router.rs`) proxies to upstream URLs and does not spawn engines. |
| D2 | One engine decodes at a time (one global fuse lock). | 4+ active HIP processes corrupt results on this card; gpu-wait cap is 2 (Brain note hip-corun-corruption 2026-11-21). |
| D3 | Hidden dump = new request fields `hidden_layer`, `hidden_file`, `hidden_from`; file format `.bhid`; one answer line `hid`. Each engine parses the keys in its own file. | `serve/serve_proto.mojo` is shared by three engines; `json_key` is usable from each engine (`serve/serve_proto.mojo:84-98`; precedent `serve/engine.mojo:2357`, `serve/spark.mojo:1227-1305`). `"hidden_layer"` does not collide with `"hidden"`: `json_key` matches the quoted key. |
| D4 | Soft prefix = the existing `embeds` field and `.bemb` file, unchanged on engine.mojo; spark gets the same field plus `embeds_pad`. | `serve/engine.mojo:945-1054`, `tools/mtmd-embed.c:4,79-85`. |
| D5 | Bridge v1 = row-wise translator: RMS norm-match in, linear path + SwiGLU MLP through a tanh gate (init 1.0), unit-norm out scaled to the speaker's median input-embedding norm. Not cross-attention. | See section 6.1. No differentiable speaker exists on this box, so the receiver cannot query. |
| D6 | Trainer in Mojo at `miniagi/xfuse/`, torch only as CPU gradient oracle `tools/xfuse_oracle.py`. | Mojo-default rule; precedent `miniagi/bridge/` (`README.md:1-10`), `tools/bridge_oracle.py:1-6`. |
| D7 | Training objective v1 is receiver-trunk-free: CE over the speaker vocabulary through the speaker's frozen input-embedding table, plus a cosine term. The plan line "CE on the speaker's continuation" is NOT met by v1. | Ornith-1.5-9B and Llama-3.1-8B exist only as GGUF (`find ~/Models -maxdepth 4 -name config.json`: no HF dir for either); the one torch path in the repo needs `--hf-dir` (`tools/p5b_lora_train.py:15,68`); the Mojo trainers have no backward through a 9B stack. Open decision for Mario in section 10. |
| D8 | Three engines at 16K do not fit resident. Members carry `resident = true or false`; a non-resident member is started, used and stopped per request. | Section 8. |

## 1. Files and owners

Shared cache root: `~/.cache/baro/xfuse/` (packs, engines, training data). Work root in the lane: `.work/xfuse/<task>/`
(`t1` .. `t5`), never `/tmp`. Receipts a report cites: `exchange/receipts/xfuse/<task>/` (small text only).

| task | owns (nobody else edits these) |
|---|---|
| t1 coordinator | `serve/src/fuse.rs` (new), `serve/src/main.rs`, `serve/src/protocol.rs`, `serve/src/engine.rs`, `serve/src/bin/stub_engine.sh`, `serve/src/bin/stub_xbridge.sh` (new), `serve/Cargo.toml`, `serve/Cargo.lock`, `serve/PROTOCOL.md`, `profiles/fuse/**`, `bench/xfuse/x0-check.sh`, `docs/lanes/2026-12-02-xfuse-t1-report.md` |
| t2 GUI | `serve/web/index.html`, `serve/web/app.js`, `serve/web/app.css`, `serve/web/sw.js`, `serve/web/test/**` (new), `docs/lanes/2026-12-02-xfuse-t2-report.md` |
| t3 engine.mojo | `serve/engine.mojo`, `serve/harness.mojo`, `serve/window.mojo`, `serve/registry.mojo`, `bench/xfuse/x2-engine-check.sh`, `docs/lanes/2026-12-02-xfuse-t3-report.md` |
| t4 spark, gemma4 | `serve/spark.mojo`, `serve/gemma4.mojo`, `bench/xfuse/x2b-spark-check.sh`, `docs/lanes/2026-12-02-xfuse-t4-report.md` |
| t5 trainer, prereg | `miniagi/xfuse/**` (new), `tools/xfuse_oracle.py` (new), `bench/xfuse/x5-protocol.md` (new), `docs/lanes/2026-12-02-xfuse-t5-report.md` |

Nobody edits: `tools/baro`, `serve/src/text.rs`, `README.md`, `docs/settings.toml` (lane-easy changes them:
`git diff --stat main...lane-easy`), `serve/serve_proto.mojo`, `serve/wire.mojo`, `serve/src/web.rs`, `docs/rules.md`.
A new env name or a lesson goes in the builder's report under `needs`; integration applies it once.

## 2. Member and preset files (TOML)

Shipped, read-only over HTTP: `profiles/fuse/members/<id>.toml`, `profiles/fuse/<name>.toml`.
User presets, writable over HTTP: `$BARO_FUSE_USER_DIR` (default `~/.config/baro/fuse`) `/<name>.toml`.
Names and ids match `[a-z0-9][a-z0-9-]{0,31}`; the file stem equals the id. A leading `~/` in a path is expanded.
Parse with the `toml` crate through serde; unknown keys are an error (a typo must not be silently inert).

### 2.1 Member: `profiles/fuse/members/<id>.toml`

```toml
[member]
id = "llama31-8b"
name = "Llama 3.1 8B Instruct"          # GUI label
family = "llama"                         # qwen35 | qwen35moe | llama | qwen2 | qwen3 | granite | spark2_5 | gemma4
engine_kind = "spark"                    # engine | spark | gemma4 (the source the binary was built from)
engine = "~/.cache/baro/xfuse/llama31-8b/engine"   # binary speaking serve/PROTOCOL.md under BARO_SERVE=1
pack = "~/.cache/baro/xfuse/llama31-8b/pack"       # BARO_PACK; holds tokenizer.json and tokenizer-meta.json
tokenizer = ""                           # optional: replaces <pack>/tokenizer.json
chat_template_file = ""                  # optional: raw Jinja, replaces the pack template
source = "~/Models/llama-3.1-8b-instruct-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"   # provenance only
hidden = 4096                            # H
layers = 32                              # N_LAYERS
vocab = 128256
think = "none"                           # tags (<think>..</think>) | none
soft_pad_id = -1                         # token id that marks soft-prefix rows; -1 = cannot be a latent speaker
vram_gb = 7.0                            # estimate until measured; admission uses max(this, last measured)

[env]                                    # extra environment of the engine process, strings
BARO_SPEC = "0"
```

Shipped members: `ornith15-9b` (family qwen35, engine_kind engine, hidden 4096, layers 32, vocab 248320, think tags,
soft_pad_id 248056 = `IMAGE_PAD`, `serve/engine.mojo:948`; pack `~/.cache/baro/ornith-1.5-9b/packs/kq`),
`llama31-8b`, `forge1-e2b` (family gemma4, engine_kind gemma4; values read from its pack `profile.txt`).
Every number in a shipped member file is read from the pack or the GGUF header by the builder, never typed from memory.

### 2.2 Preset: `profiles/fuse/<name>.toml`

```toml
[fuse]
name = "qwen-llama"
description = "Ornith-1.5-9B writes; Llama-3.1-8B thinks first."
speaker = "ornith15-9b"                  # member id; the only engine whose tokens reach the client
channel = "text"                         # text | latent | both
share = "all"                            # all | answer: member text given to the speaker (text and both)
max_member_tokens = 16000                # >= 16000 (the 16K floor); the member may stop sooner
max_soft_rows = 2048                     # latent: last N rows kept, 1 .. 4096 (IMG_CAP, serve/registry.mojo:302)
prefix_wrap = "bare"                     # v1: only "bare" (the pad run alone, no vision_start/vision_end)

[[member]]
id = "llama31-8b"
weight = 1.0                             # v1: notes are ordered by descending weight; 0 skips the member
resident = true                          # false: start, use, stop per request
system = ""                              # optional system prompt for this member
hidden_layer = 30                        # latent: source layer L; absent = layers - 2
bridge = ""                              # latent: path of the .xbr file; "" = none

[measured]                               # written ONLY by the X5 gate; refused in every HTTP body
arm_sha = "..."                          # sha256 of the arm-defining fields, section 3.6
date = "2026-12-03"
commit = "..."
receipt = "exchange/receipts/xfuse/x5/..."
n = 200
verdict = "below_text"                   # beats_text | ties_text | below_text | no_content_signal
[measured.correct]                       # correct answers per arm, out of n
speaker_alone = 0
text = 0
latent = 0
latent_shuffled = 0
latent_nocontent = 0
latent_random = 0
```

Validation (400 with the failing key): speaker is a known member and not listed under `[[member]]`; 1 to 3 members;
channel latent or both needs `bridge` on every member with weight > 0 (else 409 `fuse_bridge_missing` at load) and a
speaker with `soft_pad_id >= 0`; `max_member_tokens >= 16000`.

## 3. Coordinator (t1)

### 3.1 Flags and state

`baro-serve --fuse-dir DIR` turns fusion on (shipped dir, normally `profiles/fuse`). Without it every `/v1/fuse/*`
route answers 404 `fuse_disabled` and `/v1/models` is byte-identical to today (`serve/src/main.rs:527-535`).
`--fuse-only`: no own engine and no pack, like `--audio-only` (`serve/src/main.rs:96-102,228,260-262`); needs `--fuse-dir`.
`--help` text lists both. Env: `BARO_FUSE_USER_DIR`, `BARO_FUSE_RUN_DIR` (default `.work/xfuse/run`), `BARO_XBRIDGE`
(the bridge tool binary, section 6.5).

`App` gains `fuse: Option<fuse::Fuse>`. `Fuse` holds the member table, the preset table (re-read from disk on every
list call), the loaded engines `id -> {Engine, Text, Limits, pid, vram}` and one `tokio::sync::Mutex` that serialises
every engine request (D2). Engines start lazily, from an async handler, never from `spawn_blocking`
(PDEATHSIG is tied to the spawning thread, `serve/src/engine.rs:167-182`); `Engine::spawn` gets the member `[env]`
plus `BARO_HID=1` when the preset channel is latent or both.

### 3.2 Load, admission, VRAM read-back

Loading a preset: stop every loaded engine the new preset does not use and wait for its exit, then start the
speaker, then each resident member. Before each start:

```
free_mb = mem_info_vram_total - mem_info_vram_used        (sysfs, the card with the largest total)
need_mb = max(member.vram_gb, last measured) * 1024
start only if need_mb + 1024 <= free_mb, else 503 fuse_vram_insufficient {need_mb, free_mb, member}
```

After the ready line, read back and keep per engine: `tmax` and `kv` from the ready line (`Limits`,
`serve/src/engine.rs:38-48`), `pid`, `vram_mb` = sum of `drm-memory-vram` over the distinct `drm-client-id` entries of
`/proc/<pid>/fdinfo/*` whose `drm-pdev` is that card (confirmed by hand 2026-12-02: the fields exist on amdgpu), and the
card's `mem_info_gtt_used`. Refuse with the engine stopped again when `tmax < 16384` (409 `fuse_window_under_floor`,
the ready value in the body) or when GTT use grew by more than 256 MB during the load (503 `fuse_vram_gtt_spill`:
a pack in GTT decodes about 10 times slower with no log line). Sysfs helper precedent: `miniagi/bridge/checks.sh:27`.

### 3.3 HTTP surface

Errors use the existing shape `{"error":{"message","type","code"}}`.

| route | body | answer |
|---|---|---|
| `GET /v1/models` | | existing list plus `{"id":"fuse:<name>","object":"model","created":0,"owned_by":"mojo-baro-fuse"}` per valid preset |
| `GET /v1/fuse/members` | | `{"object":"list","data":[Member]}`; Member = the `[member]` table as JSON plus `"available": bool` (engine and pack exist) |
| `GET /v1/fuse/presets` | | `{"object":"list","data":[Preset],"loaded": name or null}` |
| `PUT /v1/fuse/presets/{name}` | Preset without `measured` | 200 Preset; 400 invalid; 400 `fuse_measured_not_writable` when the body has `measured`; 409 `fuse_preset_readonly` for a shipped name. Written to the user dir as `<name>.toml.tmp` then renamed |
| `DELETE /v1/fuse/presets/{name}` | | 200 `{"deleted":true}`; 409 `fuse_preset_readonly`; 404 |
| `POST /v1/fuse/load` | `{"preset":"<name>"}` | 200 Status when every resident engine is ready; errors of 3.2 |
| `POST /v1/fuse/unload` | | 200 Status; every fuse engine stopped |
| `GET /v1/fuse/status` | | Status |
| `POST /v1/chat/completions` | `model: "fuse:<name>"` | section 3.4; loads the preset first when needed |

Preset JSON = the TOML as JSON: `{"name","description","speaker","channel","share","max_member_tokens",
"max_soft_rows","prefix_wrap","members":[{"id","weight","resident","system","hidden_layer","bridge"}],
"source":"shipped"|"user","badge":"measured"|"unmeasured","measured":{...}|null,"arm_sha":"..."}`.

Status JSON = `{"loaded": name|null, "engines":[{"member","role":"speaker"|"member","state","pid","tmax","kv",
"vram_mb","gtt_mb"}], "vram":{"total_mb","used_mb","gtt_used_mb"}}`; `state` is the `EngineState` word.

The dispatch point is the top of `chat_completions` (`serve/src/main.rs:1989`): a body whose `model` starts with
`fuse:` goes to `fuse::chat` before `ChatReq` parsing. Fields read: `messages`, `stream`, `max_tokens` or
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (speaker only; members decode
greedy) and the extension object:

```json
"fuse": {"arm": "preset" | "speaker_alone" | "text" | "latent" | "both",
         "embeds_override": {"<member id>": "/abs/path.bemb"},
         "keep": false}
```

`arm` defaults to `preset` (the preset's channel); the other values let the X5 gate run every arm on one loaded
preset. `embeds_override` replaces the bridge output of that member with a ready `.bemb` (the member still runs; the
gate builds the shuffled, no-content and random controls with it). `keep: true` leaves the run files in place and
returns their paths. Any other request field is refused with 400 (no silently inert field).

### 3.4 One chat request

1. Members with weight > 0, in descending weight then file order, one at a time under the fuse lock (not for arm
   `speaker_alone`). Member prompt: the request's messages, with the member `system` text prepended as a system
   message when set, rendered with the member's own template (`Text::apply_chat_template`, `serve/src/text.rs:265`,
   generation prompt on), encoded with `add_special` true. Request: `n = max_member_tokens`, `spec` false, the
   tokenizer's stop ids, greedy. Arm latent or both adds `hidden_layer`, `hidden_file`, `hidden_from = n_prompt`.
2. Member text: detokenised output (`Detok`, `serve/src/text.rs:440-456`), split by `ThinkSplit`
   (`serve/src/main.rs:1717`) when the member's `think` is `tags`. `share = "all"` gives the speaker think plus
   answer; `answer` gives the answer only. The member's think and answer always stream to the client (3.5).
3. Latent: after the member's `done`, require its `hid` line and file (missing = 502 `fuse_hid_missing`; an engine
   that ignored the field must not pass). Write the spans file (6.4), run `$BARO_XBRIDGE apply` (6.5), get a `.bemb`.
   Keep the last `max_soft_rows` rows; record `truncated`.
4. Speaker prompt. Text notes (arm text or both) go in front of the last user message's text:

   ```
   You have notes from other models about the user's request. Use them as evidence, check them, and write the final answer yourself.

   <notes model="{member name}">
   {member text}
   </notes>

   {original user text}
   ```

   Latent rows (arm latent or both): one line per member, placed after the notes and before the user text:
   `<latent model="{member name}">` + the speaker's pad token string repeated n_tok times + `</latent>`. After
   encoding, the count of `soft_pad_id` ids must equal the sum of n_tok (else 500 `fuse_soft_pad_mismatch`); the
   request carries `embeds: [one .bemb per member, in prompt order]` (`serve/src/protocol.rs:147-150`) and, for a
   spark speaker, `embeds_pad`.
5. Speaker request: `n` from the client (default up to the window), sampler fields from the client, `spec` false when
   `embeds` is set. Its tokens stream as ordinary chat chunks with `reasoning_content` split as today
   (`serve/src/main.rs:2231-2243`).
6. Stop every non-resident member right after its step 1 to 3. Delete the run files unless `keep`.
7. A client that drops the stream cancels the active engine request (`Engine::cancel`, `serve/src/engine.rs:302`).

Run files: `$BARO_FUSE_RUN_DIR/<chat id>-<member id>.{bhid,spans,bemb}`.

### 3.5 Streaming and metadata

SSE, same framing as today. Before the speaker's chunks, member activity arrives as chunks with empty `choices`
(the shape `hidden` rows already use, `serve/src/main.rs:2258-2260`), so an OpenAI client ignores them:

```json
{"id":"chatcmpl-N","object":"chat.completion.chunk","created":T,"model":"fuse:qwen-llama","choices":[],
 "fuse":{"member":"llama31-8b","phase":"start"|"think"|"answer"|"bridge"|"done","delta":"text for think and answer"}}
```

The last chunk (the one with `finish_reason`) and the non-streaming response carry:

```json
"fuse": {"preset":"qwen-llama","arm":"text","channel":"text","badge":"unmeasured","arm_sha":"...",
  "members":[{"id":"llama31-8b","role":"member","prompt_tokens":0,"tokens":0,"tok_s":0.0,"tmax":16384,"kv":"int8",
              "vram_mb":0,"hidden_layer":30,"hid_rows":0,"soft_rows":0,"truncated":false,
              "bridge":"/abs/x.xbr","bridge_sha":"...","text":"...","think":"...",
              "files":{"bhid":"...","spans":"...","bemb":"..."}}],
  "speaker":{"id":"ornith15-9b","tmax":16384,"kv":"int8","vram_mb":0,"prompt_tokens":0,"tokens":0,"tok_s":0.0},
  "vram":{"total_mb":0,"used_mb":0,"gtt_used_mb":0}}
```

`text` and `think` only in the non-streaming response; `files` only with `keep`; latent keys only on latent arms.
Every value is read back from the running system (ready line, done line, sysfs), never copied from the preset.

### 3.6 Badge

`arm_sha` = sha256 of the canonical JSON of `{speaker, channel, share, max_member_tokens, max_soft_rows, prefix_wrap,
members:[{id, weight, system, hidden_layer, bridge_sha}]}` plus each used member's pack `identity.json` `pack_sha256`
when the file exists. `badge = "measured"` only when `[measured].arm_sha` equals the recomputed value. The HTTP save
never writes `[measured]`, and a user preset that shadows nothing cannot inherit it: a gate the candidate can write is
not a gate.

### 3.7 Wire additions in `serve/src/protocol.rs`

`Request` gains `hidden_layer: Option<u32>`, `hidden_file: Option<String>`, `hidden_from: Option<u32>`,
`embeds_pad: Option<u32>`, each `skip_serializing_if = "Option::is_none"` so every existing request line stays
byte-identical. `EngineMsg` gains `Hid { id, rows, layer, file }` parsed from `{"id":ID,"hid":{...}}`;
`Event` gains `Hid`. A unit test pins both.

## 4. Hidden dump (t3, t4)

### 4.1 Request fields (engine stdin)

| key | type | meaning |
|---|---|---|
| `hidden_layer` | int | L, 0-based, `0 <= L < N_LAYERS`. The row is the residual stream after block L: llama.cpp `l_out-L`, the `r` field of the capture format (`mojo-neuron docs/format-capture.md:32`), `x_d` after the layer loop body on spark (`serve/spark.mojo:1667-1668`). Not the post-final-norm row of `hidden` (`serve/PROTOCOL.md:73`). |
| `hidden_file` | string | absolute output path, no escapes beyond `json_str` (`serve/serve_proto.mojo:101`). Required with `hidden_layer`. |
| `hidden_from` | int | first position written, default 0. Rows are positions `hidden_from .. n_prompt + n_generated - 2`: every position that was fed as an input. The last generated token is never fed and has no row. |

The engine must be started with `BARO_HID=1`. Without it a request with `hidden_layer` gets an error line
`hidden_layer needs the engine started with BARO_HID=1`. With `BARO_HID=1` a request WITHOUT `hidden_layer` produces
the same token ids as an engine without the env (gate, section 4.4). A request with `hidden_layer` runs with
speculation and the megakernel off (as `hidden` and capture requests do, `serve/PROTOCOL.md:184-188`,
`serve/engine.mojo:2903-2910`). Refused with an error line, engine alive: bad layer, missing or relative file,
`hidden_from` past the last row, the multi-session path (`BARO_SEQS > 1`, `serve/PROTOCOL.md:236`), and
`hidden_layer` together with `embeds` in v1.

### 4.2 Answer line

Printed once, after the file is complete (written as `<file>.tmp`, then renamed), before `done`:

```
{"id":ID,"hid":{"rows":N,"layer":L,"file":"/abs/path.bhid"}}
```

### 4.3 File format `.bhid` (little endian)

```
offset  size            field
0       4               magic "BHID"
4       4               u32 version = 1
8       4               u32 n_rows
12      4               u32 n_embd (H of this engine)
16      4               u32 layer (L)
20      4               u32 pos0 (position of row 0 = hidden_from)
24      4               u32 n_prompt (prompt length of the request, soft rows included)
28      4               u32 flags: bit 0 = at least one row came from a batched prefill chunk
32      4 * n_rows      i32 tok[r]: the token id fed at position pos0 + r; -1 for a soft row
32+4n   4 * n_rows * H  f32 rows, row major
```

File size = `32 + 4 n + 4 n H` exactly; a reader refuses anything else. Values are the f32 the engine holds; no f16.

### 4.4 Checks every dumping engine passes (the byte test)

1. Determinism: the same request twice gives the same file sha256.
2. Host-oracle byte equality, batched prefill off (engine.mojo `BARO_PREFILL=0`, `serve/engine.mojo:1889`; spark
   `BARO_PREFILL_ROWS=0`, `serve/spark.mojo:1106`): the row of position p equals, byte for byte, the row the engine's
   own existing host dump holds for that position and layer. Oracles: engine.mojo `BARO_DUMP` slot `2L+1`
   (`serve/engine.mojo:1815-1818,3124-3127`); spark `BARO_DUMP_LAYERS` (all layers at `pos == n_prompt - 1`,
   `serve/spark.mojo:932,1667-1671`), reached for an earlier position p by a second run on the prompt cut to p+1
   tokens; gemma4 `BARO_DUMP_DIR` `l_out-L` (`serve/gemma4.mojo:9,446-457`). At least 3 positions, one of them a
   generated position.
3. Batched prefill on (the served path): rows of chunked positions against the one-position rows: report median
   relative L2 and minimum cosine; expected class `format-capture.md:58-60` (median rel L2 about 0.003, cosine
   at least 0.996). Flag bit 0 set.
4. Against llama.cpp: `hidden-probe-dump GGUF PROMPTS OUT` then `hidden-probe sim` on `l_out-L` (a `.bhid` payload is
   a tdiff tensor: `tail -c +$((33 + 4*n))` gives `data.bin`, index line `l_out-L f32 0 n*H`): mean cosine reported;
   below 0.99 is a FAIL of the layer convention, not a tolerance to widen.
5. Inert-flag guard: `BARO_HID=1` without the field gives the token ids of the same engine without the env on one
   prompt; and a request with the field on an engine without `BARO_HID=1` gives the error line.
6. Header fields and file size as 4.3; `tok[r]` equals the prompt or generated id at that position.

Every run: `BARO_TMAX >= 16384` (spark: the profile's comptime TMAX), `max_tokens`/`n` cap `>= 16000` on the request
(the member stops sooner at EOS), under `gpu-wait run --timeout S`, env inside the queued command.

### 4.5 Engine notes

engine.mojo (t3): the capture staging already holds the row: one-position path plane 2 (`serve/window.mojo:2251`),
batched prefill plane 2 (`serve/window.mojo:737-750`), slot map `cap_slot` (`serve/window.mojo:921-925`), writers
`serve/harness.mojo:754-831`, call site `serve/engine.mojo:2903-2910`, request-field precedent `capture`
(`serve/engine.mojo:2355-2369`). `BARO_HID=1` allocates one staging slot whose layer is set per request. Dense
qwen35 first; MoE may answer the error line `hidden_layer: dense qwen35 only` (as capture, `serve/engine.mojo:1881-1882`).

spark (t4): the row is `x_d` after the body of layer L (`serve/spark.mojo:1576-1671`); batched prefill
(`prefill_rows`, `serve/spark.mojo:469,1532-1536`) needs its own tap or is off for a request with `hidden_layer`
(then flag bit 0 stays 0; say which in the report). The refusal at `serve/spark.mojo:1388-1389` is for `hidden`,
not for `hidden_layer`.

gemma4 (t4): member role only. Same three fields, same file, same line; the per-layer rows exist for the dump
(`serve/gemma4.mojo:394-407`). No `embeds` on gemma4 in v1.

## 5. Soft prefix: `.bemb` as the engine reads it today, and spark `embeds`

Reader: `stage_vision`, `serve/engine.mojo:979-1054`. Writer: `tools/mtmd-embed.c:79-85`.

```
offset  size            field                         engine check
0       4               magic "BEMB"                  serve/engine.mojo:1006
4       4               u32 version = 1               not read
8       4               u32 n_tok                     must equal the pad run length (1013)
12      4               u32 n_embd                    must equal H (1011)
16      4               u32 n_pos                     positions the run advances (1032)
20      12 * n_tok      i32 (t, x, y) per row         rope position of row j = (p + t, p + y, p + x) (1022-1027)
20+12n  4 * n_tok * H   f32 rows                      copied to img_h (1029-1030)
```

File size must be `20 + 12 n_tok + 4 n_tok H` (1017-1019). One file per run of `IMAGE_PAD` (248056,
`serve/engine.mojo:948`) ids in the prompt, in order (990-1036); all runs together at most `IMG_CAP` = 4096 rows
(`serve/registry.mojo:302`). The request field is `"embeds":["/abs/a.bemb",...]` (`serve/engine.mojo:945-971`). A
request with `embeds` runs with the megakernel and prefix checkpoints off (1053) and is refused on the multi-session
path (1142). `BARO_SEMANTIC_ADAPTER_DIR` must stay unset: it rewrites the rows in place (1037-1043).

A fuse soft prefix is a text-like run: `(t, x, y) = (j, j, j)` for row j and `n_pos = n_tok`, so each row takes the
rope position an ordinary token would (text tokens get `(p, p, p)`, 992-995). The bridge tool writes exactly that.

spark `embeds` (t4), new: `"embeds":[paths]` plus `"embeds_pad": ID`. Each run of `ID` in the prompt takes one file,
in order; `n_tok` equals the run length, `n_embd` equals H, `n_pos` equals `n_tok` (anything else is an error line:
spark has 1-D rope only). At a soft position the row is copied into `x_d` instead of the `k_emb` launch
(the existing soft-row seam, `serve/spark.mojo:1565-1575`); batched prefill is off for that request (as for the
semantic path, `serve/spark.mojo:1532`). `embeds` without `embeds_pad`, a count mismatch, a bad file: error line.
The `semantic_*` path (`serve/spark.mojo:1040-1078,1257-1267`) is left as it is: it is a one-shot binding
(`serve/spark.mojo:1372-1373`) and not the fuse path. Byte test: a `.bemb` whose rows are the model's own input
embeddings of tokens T gives the same token ids as the plain prompt with T at those positions; a `.bemb` of another
token run gives different ids (reverse arm).

## 6. Bridge

### 6.1 Why a row-wise MLP translator and not gated cross-attention

1. The gain of cross-attention in the source papers comes from the receiver querying the sender under a loss that
   flows through the receiver (MoT 58.06 without, 60.53 with; C2C 20.70 replace, 44.88 fuse plus residual: latent
   skill `fuser-training.md`). That gradient does not exist here (D7). With a per-row target the attention has
   nothing to learn that the C2C string-coverage alignment does not already give in closed form.
2. The only cross-family injection seam is the input soft prefix (section 5). "Keep the receiver's own state and
   add a gated read" needs a per-step hook inside the speaker, which no engine has. At the input, the receiver's own
   state is the text itself: that is channel `both` (latent beside the text notes; bridge-design rule 5: exact names
   and numbers need the discrete channel).
3. A row-wise map is a bag of independent (member row, speaker token) pairs: no sequence code, a gradient oracle of
   a few lines, a smoke in minutes, CPU apply at serve time (no third HIP process, D2).

The gate keeps the warm-init rule (tanh(1), bridge-design rule 2) and gives a byte check: at gate 0 the output
equals the linear path.

### 6.2 Model

```
x   member row at layer L                [hm]
m   = x / rms(x) * gm                    rms over hm, eps 1e-6          norm-match in
y   = m.wp + tanh(g) * ((silu(m.w1) * (m.w3)).w2)
yh  = y / max(|y|2, 1e-6)
out = nu * yh                            nu = median L2 norm of the speaker's input-embedding rows   norm-match out
```

Tensors (row major, `[in, out]`, `y = x.W`): `gm [hm]` init 1, `wp [hm, hs]`, `w1 [hm, r]`, `w3 [hm, r]`,
`w2 [r, hs]`, `g [1]` init 1.0. Default `r = 1024`: 29.4 M parameters at hm = hs = 4096. Weight decay on
`wp w1 w3 w2` only. Kernels to reuse: `Gemm` (`miniagi/latent/lops.mojo:128-144`), `rmsn_fwd_k`, `rmsn_dx_k`,
`ce_big_k`, `cos_k` (`miniagi/bridge/bkern.mojo:18,40,141,198`), `swiglu_fwd_k`, `swiglu_bwd_k`
(`miniagi/train/ops.mojo:80,88`), `sumsq_k`, `clip_k`, `adamw_k` (`miniagi/latent/lops.mojo:2275,2315,2337`).

### 6.3 Loss (v1, `loss=align`)

Per aligned row with speaker token `s`: `z = (yh . Eh^T) / tau`, `Eh` = the speaker embedding table with unit rows,
`tau = 0.05`; `loss = CE(z, s) + lam * (1 - yh . Eh[s])`, `lam = 1`, mean over the batch rows.
`E` is `token_embd.weight` of the speaker pack: for the Ornith kq pack `bf16`, offset 0, 248320 x 4096
(`index.txt` line 1: `token_embd.weight bf16 0 1017118720`; line format `name dtype byte_offset n_elem`).

### 6.4 Alignment (C2C string-coverage rule) and the spans file

Text T = the member's detokenised text for the dumped rows. Member token r covers bytes `(mo[r-1], mo[r]]`, speaker
token j of `encode_speaker(T)` covers `(so[j-1], so[j]]`. Both lists are divided by their own last entry before use,
so a round-trip length difference cannot break the join. For speaker token j the source row is
`a(j) = argmax_r |span_s(j) intersect span_m(r)|`, ties to the larger r (the later row has seen every byte of the
token). One output row per speaker token. This function lives in exactly one place, `miniagi/xfuse/xalign.mojo`,
used by training-data build and by apply.

Spans file (text, two lines), written by the coordinator at serve time and by the data build at train time:

```
m <mo[0]> <mo[1]> ... <mo[n_rows-1]>      cumulative end byte offset of each .bhid row's token in T
s <so[0]> <so[1]> ... <so[n_out-1]>       cumulative end byte offset of each speaker token of T
```

Offsets come from prefix decodes (`len(decode(ids[0..=i]))`), so they are consistent by construction.

### 6.5 Tool `xbridge` (CPU, `miniagi/xfuse/xbridge.mojo`; the coordinator calls it as `$BARO_XBRIDGE`)

```
xbridge apply   BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N]     exit 0 and one JSON line {"rows":N,"n_embd":H,"ms":T,"bridge_sha":"..."}
xbridge pairs   IN.bhid SPANS SPEAKER_IDS.txt DATA_DIR ITEM_ID SPLIT   append aligned rows to a dataset (6.6)
xbridge control KIND SEED N_TOK NU SPEAKER_PACK OUT.bemb           KIND = random | filler (section 7)
xbridge info    FILE                                               header of a .xbr, .bhid or .bemb
```

Refusals (exit non-zero, `FAIL <step>: <reason>`): `layer`, `hm` or member id of the `.bhid` and the `.xbr` differ;
size mismatch; a spans count that differs from `n_rows`. `apply` writes `(t,x,y) = (j,j,j)`, `n_pos = n_tok`.

### 6.6 Dataset directory (`~/.cache/baro/xfuse/<member>-to-<speaker>/data/`)

```
meta.txt    hm=4096 hs=4096 vocab=248320 layer=30 member=llama31-8b speaker=ornith15-9b src=engine|llamacpp n=N nu=F speaker_pack=PATH speaker_pack_sha=SHA
rows.f32    [n, hm] f32, one member row per speaker token (already aligned)
tgt.i32     [n] speaker token id
item.i32    [n] item index
items.tsv   item_id  split(train|val|test)  n_rows  text_sha256        split by item, never by row
```

`src=llamacpp` marks rows taken with `hidden-probe-dump` (llama.cpp CPU): good for a smoke, never for a served bridge
(train and serve must read the same engine path, `fuser-training.md` rule 6).

### 6.7 Bridge file `.xbr`

One ASCII header line, then the flat f32 parameters in `order` (same convention as `miniagi/bridge/README.md:66-78`):

```
baro-xbridge v1 step=300 seed=1 hm=4096 hs=4096 r=1024 layer=30 nu=0.8125 tau=0.05 loss=align member=llama31-8b speaker=ornith15-9b src=engine member_pack_sha=... speaker_pack_sha=... np=29364225 order=gm wp w1 w3 w2 g
```

`np` = 4096 + 4096 x 4096 + 3 x 4096 x 1024 + 1 at the default sizes; the `nu` value above is a placeholder, the real
one is computed from the speaker pack by the data build. `bridge_sha` = sha256 of the whole file.

### 6.8 Trainer `xfuse` (GPU, `miniagi/xfuse/xfuse.mojo`)

```
xfuse train data=DIR out=DIR [steps=300 b=512 seed=1 lr=3e-4 warmup=30 wd=0.01 clip=1 r=1024 ginit=1.0 lam=1.0
            tau=0.05 every=25 ckpt=100 shuffle=0 resume=PATH items=N]
xfuse check data=DIR case=DIR          dump params.f32 and grad.f32 of batch 0 for the oracle, exit
xfuse gate0 data=DIR                   with g = 0 the output equals the linear path byte for byte, exit
```

AdamW (0.9, 0.999, 1e-8), fp32 master weights and moments, global-norm clip, linear warmup then cosine to 0 at
`steps`. `out/step-N.xbr` every `ckpt` steps and at the end, written before any buffer is freed, plus
`out/step-N.opt` (moments, step, RNG state): `resume=` continues byte-identically to an uninterrupted run
(resumable standard, `miniagi/latent/metis-train.sh`). `shuffle=1` trains with the rows of each train item swapped
for another item's rows (a fixed derangement by seed): the shuffled-sender control. Log line every `every` steps:
train and val loss, val top-1, val cosine, `sep` (val loss with the next item's rows minus matched), `tanh(g)`,
grad norm and clip factor, ms/step. `RESULT` line: ms/step, rows/s, peak VRAM (`mem_info_vram_used`), peak RSS.
NaN in loss or parameters: `FAIL nan: step N`, non-zero exit.

Checks (`miniagi/xfuse/checks.sh`, receipts `exchange/receipts/xfuse/t5/`): gradient oracle on a tiny config, f32,
rel L2 at most 1e-4 per tensor (`tools/xfuse_oracle.py gen|check`); gate-0 identity; two same-seed runs with
byte-identical `step-N.xbr`; resume identity; smoke (section 6.9).

### 6.9 Smoke (minutes) and what it may claim

Data: 80 GSM8K train items (`~/Models/datasets/gsm8k/main/train.jsonl`), text = the item's worked answer; member
rows = Llama-3.1-8B layer 30 from `hidden-probe-dump` (`src=llamacpp`); 64 train, 16 val, split by item.
Predictions are committed in `miniagi/xfuse/PREDICTIONS-smoke.md` BEFORE the first run:
(a) matched: val CE at step 300 is at least 1.0 nat under val CE at step 0, and val top-1 is above the share of the
most frequent target token; (b) `shuffle=1`: val CE at step 300 is at least 1.0 nat above the matched run's;
(c) rerun and resume identity; (d) oracle bar. A miss is reported as measured, never re-cut. The smoke proves the
trainer, not the bridge: 300 steps on 64 items is far under the budget of a real run (C2C: loss flat at about 250
steps of macro batch 256).

## 7. X5 gate: arms, controls, frozen file (`bench/xfuse/x5-protocol.md`, t5 writes it before any result run)

Six arms, one loaded preset, selected per request (3.3). The member runs ONCE per item with `keep: true`; every
latent arm reuses that `.bhid`, so the arms differ only in what the speaker reads.

| arm | speaker reads | rules out |
|---|---|---|
| `speaker_alone` | the conversation | nothing; the floor |
| `text` | notes block with the member's text (`share = all`) | latent beating a weak text channel |
| `latent` | bridge rows of the member's own hidden rows | |
| `latent_shuffled` | the bridge rows of ANOTHER test item (fixed derangement, seed in the file), through `embeds_override` | any on-manifold prefix helps |
| `latent_nocontent` | same row count, every row = `nu * Eh[filler]`, filler = the speaker's token for one space (`xbridge control filler`) | extra slots or position shift help |
| `latent_random` | same row count, iid Gaussian rows scaled to L2 norm `nu`, seed = item index (`xbridge control random`) | norm and count alone help |

Channel `both` is served but is outside the frozen six; a `both` number is exploratory.

Frozen now by the file: items (GSM8K test and the multi-hop test split of `tools/latent-data.mojo:1-18`, ids listed
by sha), N per task, the checker (final-answer exact match, the scorer of `latent-data score`), prompts, the preset
and its `arm_sha`, bridge sha, engine and pack shas, thinking ON for every arm (stated per arm in the report),
`BARO_TMAX >= 16384` and `max_tokens 16000` on every request, greedy decode, seeds, chunking (25 items per
`gpu-wait` job, resumable, a done marker per chunk), the read-back list (tmax, kv, path word, fail word, hid rows,
soft rows, bridge sha on EVERY request; a request without them voids its item).

Tests (paired, exact McNemar, alpha 0.05, per task and pooled): content signal = `latent` above each of
`latent_shuffled`, `latent_nocontent`, `latent_random`; channel comparison = `latent` against `text`; helpfulness =
`text` and `latent` against `speaker_alone`.

Direction predictions frozen now: P1 `text >= speaker_alone`; P2 `latent < text` (v1 has no receiver gradient);
P3 `latent` above all three latent controls; P4 `latent_random` and `latent_nocontent` at or below `speaker_alone`.
Point predictions per arm are added by a second commit after an `EXPLORE=1` pilot on the VAL split (exit 3, verdict
`UNVERIFIED`, never the test split), still before the result run. If `speaker_alone` is at 95 % or above in the
pilot, the set cannot show a gain and a harder set is frozen instead.

Verdict words (no minimum-gain line; a low number means optimize): `no_content_signal` (P3 fails for any control),
`below_text`, `ties_text` (no significant difference), `beats_text`. The gate writes `[measured]` (2.2) for the
preset of each arm whose run is complete and whose read-backs are all present; the GUI badge shows the counts and
the verdict word, whatever they are. Receipts: `exchange/receipts/xfuse/x5/`.

## 8. VRAM at 16K (card 25.75 GB; desktop holds 1.7 to 2.0 GB, read 2026-12-02)

| engine | weights | KV at 16384 | scratch | total | source |
|---|---|---|---|---|---|
| Ornith-1.5-9B kq (speaker) | 7.23 GB | 0.67 GB (40960 B/token) | 1.0 GB assumed | 8.90 GB | `pack-fit ~/.cache/baro/ornith-1.5-9b/packs/kq --tmax 16384`, run 2026-12-02: FITS, headroom 14.9 GB |
| Llama-3.1-8B Q4_K_M | about 4.9 GB (GGUF size) | f32 4.29 GB (32 layers x 8 KV heads x 128 x 2 x 4 B = 262144 B/token); int8 1.07 GB | 1.0 GB assumed | f32 10.2 GB, int8 7.0 GB | ESTIMATE; measure with `pack-fit` after the pack is built |
| Forge-1 Gemma-4-E2B f16 | 9.27 GB (GGUF read in place, `serve/gemma4.mojo:1`) | under 1 GB, to measure | 1.0 GB assumed | about 10.5 GB | ESTIMATE |

Pair: 8.9 + 7.0 = 15.9 GB (Llama int8 KV, `BARO_KVQ=int8` build) or 19.1 GB (f32) of about 23.8 GB free: both fit on
paper; int8 is the default because a pack that spills to GTT gives no log line. Trio resident: 8.9 + 7.0 + 10.5 =
26.4 GB: does NOT fit. Trio plan: Gemma `resident = false` (start, think, dump, stop, then the next engine), or a
smaller Gemma pack once one exists. Every number above the first row is replaced by the measured read-back of 3.2
in the member file (`vram_gb`) the first time the engine runs. The engine pool stays at
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2` (`serve/src/engine.rs:157-159`). Before two engines start:
`pack-fit` on each pack with the measured free VRAM, and `gpu-wait list`.

## 9. Readers of every state this lane changes

| state | readers | what must still hold |
|---|---|---|
| `/v1/models`, `/health`, chat routes of baro-serve | every baro-serve client, `tools/baro serve` (`tools/baro:485-495`), lane-easy's `baro serve`, the router probe | without `--fuse-dir` every response is byte-identical to `652dcfd`; t1 proves it on `/v1/models` and one chat |
| engine request line | engines built before this lane | absent fields serialise to the old line (3.7); an old engine ignores unknown keys (`serve/PROTOCOL.md:200-203`), so the coordinator requires the `hid` line (3.4 step 3) |
| engine stdout | `parse_line` in `serve/src/protocol.rs` | an unparsed JSON line is a log line (`serve/PROTOCOL.md:61-63`); t1 adds the `hid` message |
| `serve/web/*` | the service worker cache: cache-first for the shell (`serve/web/sw.js:28-46`) | any change to `index.html`, `app.js` or `app.css` bumps `CACHE` (`serve/web/sw.js:3`) to `baro-shell-v4`; the old cache is dropped on activate (`sw.js:19-26`). No new shipped asset file: the embed table is fixed (`serve/src/web.rs:16-45`) and `SHELL` is fixed (`sw.js:4-11`) |
| `~/.cache/baro/xfuse/llama31-8b/engine` | the `llama31-8b` member file, t1's checks | t4 replaces it (atomic rename) only after its identity check: same token ids as the baseline engine on a request without the new fields |
| `.bhid`, spans, `.bemb`, `.xbr` | coordinator (Rust), `xbridge` (Mojo), three engines | byte layouts of 4.3, 5, 6.4, 6.7; a format change bumps `version` |

## 10. Open, for Mario (not narrowed silently)

1. D7: a bridge trained with CE through the speaker (the plan's X3 wording, the route by which C2C and SwaT beat
   text) needs a differentiable speaker. Options: an HF checkpoint of the speaker for a torch run (a weight download:
   owner yes), a speaker that has one on disk today (Qwythos-9B `hf/`, Qwen3-8B, gemma-4-e2b-base), or a pre-head
   gated reader inside the engine (the `miniagi/bridge` reader A shape) with a per-token hook. v1 ships the
   trunk-free translator and predicts `latent < text` (P2).
2. Gemma-4-E2B at f16 is 9.27 GB; a trio stays time-sliced until a smaller pack exists.
3. `weight` has no numeric effect in v1 (order and skip only): there is no logit sum across vocabularies.

## 11. Integration after the five builders (not a builder task)

`tools/ci-checks.sh` (settings and census docs for `BARO_HID`, `BARO_FUSE_USER_DIR`, `BARO_FUSE_RUN_DIR`,
`BARO_XBRIDGE`), `bench/preflight.sh` in a 24G scope, `./run-tests.sh` under gpu-wait, then X4 (set `BARO_XBRIDGE`,
train the real bridge from engine dumps, chat with channel latent), then X5.
