# xfuse t1 report: X0, the fuse coordinator in baro-serve (2026-12-02)

Lane `lane-xfuse`, worktree `mojo-baro-lanes/xfuse`, spec `docs/design/xfuse.md` (e607b7b). Skills loaded: mojo-baro,
latent, model-bringup, dev-practice-hub, bench-gates, lanes.

## What landed

| piece | where |
|---|---|
| coordinator: member and preset TOML (unknown key = error), lazy `Engine::spawn` per member with one `Text`, decode lock, admission and read-back (sysfs, `/proc/PID/fdinfo` `drm-memory-vram`), `/v1/fuse/*` routes, chat flow, SSE and fuse block, `arm_sha`, badge, latent path (hid line required, spans, `$BARO_XBRIDGE apply`, embeds with the pad run, `embeds_override`, `keep`) | `serve/src/fuse.rs` |
| wire: `hidden_layer hidden_file hidden_from embeds_pad` (absent = same bytes), `hid` message, `Event::Hid`, `Engine.pid`, `kv_reported` | `serve/src/protocol.rs`, `engine.rs` |
| flags `--fuse-dir`, `--fuse-only`, `/v1/models` entries, dispatch of `model: "fuse:*"` | `serve/src/main.rs` |
| stubs (shell, need jq) that write valid `.bhid` and `.bemb` | `serve/src/bin/stub_engine.sh`, `stub_xbridge.sh` |
| members and presets | `profiles/fuse/` |
| gate | `bench/xfuse/x0-check.sh` |
| docs | `serve/PROTOCOL.md` (xfuse section) |

Commits (by pathspec): 7ae5cf9 coordinator, 172001b kv word, 890dcd7 profiles, 215d89a PROTOCOL.md, 56c5363 x0-check,
5468f14 speaker cap and real VRAM numbers, then the llama32-1b profiles and the x0-check fixes (`git log lane-xfuse`).

## Checks and results

| check | command | result |
|---|---|---|
| unit tests | `cd serve && cargo test --bins` | 179 + 24 pass (the 24 fuse tests over stub processes, plus the protocol tests) |
| lint | `cargo clippy --bins --all-targets -- -D warnings` | clean (two old `engine.rs` lints fixed on the way) |
| stub stage | `bash bench/xfuse/x0-check.sh cpu` | PASS: text channel stream and not, latent plumbing (hid, spans, bridge apply, embeds line, BARO_HID on the member, keep), 409 readonly and bridge_missing, 400 measured and bad arm, 503 vram_insufficient |
| readers | same stage, `cpu-readers` | without `--fuse-dir`, `/v1/models` (171 bytes) and one chat response are byte-identical to the binary built from e607b7b; shown to FAIL against a binary run with fusion on |
| real engines | `bash bench/xfuse/x0-check.sh gpu` (one `gpu-wait run` job) | see "GPU stage" below |

### GPU stage (real engines, `gpu-wait run --shared --vram 19`)

Receipt `exchange/receipts/xfuse/t1/x0-gpu-run.log` (all PASS). The inner stage, inside the job:

1. `baro-serve --fuse-only --fuse-dir profiles/fuse --port 0` printed `ready`; `GET /v1/models` lists `fuse:qwen-llama` and
   `fuse:qwen-llama1b`.
2. `POST /v1/fuse/load {"preset":"qwen-llama"}` (Ornith + Llama-3.1-8B): 503 `fuse_vram_insufficient`
   `{need_mb 11162, free_mb 8911, member llama31-8b}`: the shipped pair does not fit (see below). Receipt
   `x0-gpu-pair8b-refusal.json`.
3. Streamed chat `model fuse:qwen-llama1b`, GSM8K-style question, `max_tokens 16000`: member chunks (Llama-3.2-1B, phases
   start, answer, done) arrive first with empty `choices`, then the Ornith speaker's text (it answered 72, the right
   number). Last chunk: members[0] tmax 16384, vram_mb 3139; speaker tmax 16384, vram_mb 14188 (both from fdinfo), speaker
   `max_tokens_asked 16000`, `max_tokens 16000`, finish `stop`. Receipts `x0-gpu-last-chunk.json`, `x0-gpu-member-head.txt`,
   `x0-gpu-speaker-head.txt`.
4. `GET /v1/fuse/status`: both engines idle, tmax 16384, `vram.used_mb` 18879 inside the two sysfs readings around the
   call (18879 .. 18879), engines hold 17327 MiB of it, gtt 151 MiB. Non-streaming chat carries the member text and the same
   fuse block (`x0-gpu-nonstream.json`); `unload` leaves no engine.

The brief's literal done check names Llama-3.1-8B. That pair is measured not to fit, so the check ran as step 2 (the real
admission refusal with real numbers) plus step 3 on the pair that fits. UNVERIFIED: a chat on `qwen-llama` itself.

## Measured, not estimated (fdinfo `drm-memory-vram` of the engine pid, one engine alone, tmax 16384)

| engine | MiB | note |
|---|---|---|
| Ornith-1.5-9B kq (qwen35, `engine.mojo`) | 14186 | pack 6.9 GiB plus 7.0 GiB window buffers; `pack-fit` and spec section 8 said 8.9 GB. The dense window costs hundreds of KB per token (KV is 64 KB of it), so a window above 16384 does not fit next to a second engine |
| Llama-3.1-8B Q4_K_M, spark, f32 KV | 11134 (sysfs delta 11282) | the int8 build was 7812 and answers garbage |
| Llama-3.2-1B Q4_K_M, spark, f32 KV | 3420 (sysfs delta 3464) | |
| Forge-1 E2B (gemma4) | not run | engine not built yet (t4) |

Ornith plus Llama-3.1-8B = 25320 MiB on a 24560 MiB card: the shipped preset `qwen-llama` cannot load. It is refused
with 503 `fuse_vram_insufficient` (`need_mb`, `free_mb`, `member`), the real numbers are in
`exchange/receipts/xfuse/t1/x0-gpu-pair8b-refusal.json`. `qwen-llama1b` (Llama-3.2-1B, 3.4 GiB) is the pair that runs.

## Findings (each cost a turn or changes a plan)

1. spark.mojo accepts `-D BARO_KVQ=int8` at comptime but has no int8 KV path: the Llama-3.1-8B int8 build generated
   `14924 220 279 1887 320 320 ...` (with and without `BARO_PREFILL_ROWS=0`), the f32 build answered "The sum of 17 and 25
   is 42." for the same chat prompt. The binary is kept as `~/.cache/baro/xfuse/llama31-8b/engine-int8-broken`.
2. A kq pack refuses to start with `BARO_SPEC=1` ("kq pack: the MTP draft reads q4/q8 only"), and baro-serve exports
   `BARO_SPEC=1` to every child by default: the Ornith member file sets `BARO_SPEC=0`.
3. The spark ready line has no `kv` key; `parse_line` defaults the word to `f32`. The fuse block prints `"unreported"`
   (`kv_reported` on `ReadyData` and `Limits`) instead of a guess.
4. A stale `.work/gen-profile` binary (10-26) emitted a profile without `QK_NORM`; the engine build failed. Tools for the
   assets are now built from the same `git archive` as the engine (`.work/xfuse/t1/bin`).
5. Speaker prompt (notes) plus `max_tokens 16000` can exceed the 16384 window: the coordinator cuts the speaker `n` to the
   room left and says so (`speaker.max_tokens_asked`, `max_tokens`). A bigger window needs VRAM the second engine holds.
6. The GTT check compares `mem_info_gtt_used` before and after the load; another job allocating more than 256 MiB of GTT
   during a 25 s load would refuse a good engine (spec behaviour, noted).

## Assets (all under `~/.cache/baro/xfuse/`, commands and sha256 in each `DONE`)

- `llama31-8b/`: `pack/` (profile.mojo with TMAX 16384, pack, tokenizer.json, tokenizer-meta.json), `engine-base` and `engine`
  (f32 KV; t4 replaces `engine` after its identity check), `engine-int8-broken`.
- `llama32-1b/`: same layout, f32 KV.
- `ornith15-9b/engine` (built from the snapshot, `engine.sha256`), pack `~/.cache/baro/ornith-1.5-9b/packs/kq`.
- `forge1-e2b/pack`: `tools/gemma4-pack.mojo` output (pack.bin links the GGUF), `tokenizer.json` links
  `~/Models/gemma-4-e2b-base/tokenizer.json`, meta from the GGUF; no engine yet (member lists `available: false`).
- Source snapshot `.work/xfuse/t1/src` (git archive e607b7b), base binary `.work/xfuse/t1/base-target/release/baro-serve`.
- Receipts (small text): `exchange/receipts/xfuse/t1/`.

## Not verified

- The real bridge: no trained `.xbr` exists. The latent path is verified over `stub_xbridge.sh` and stub engines only; the
  real `xbridge apply` CLI shape comes from the spec, not from a run. `fuse_hid_missing` is exercised against a stub that
  ignores `hidden_layer`; the real engines have no `hidden_layer` yet (t3, t4).
- `fuse_vram_gtt_spill` is exercised with a stub that writes a fake `mem_info_gtt_used`, not with a real spill.
- A client disconnect cancelling the real engine request: stub only (`a_dropped_stream_cancels_the_member`).
- Think-tag members (`think = "tags"`) run through `ThinkSplit` for the Ornith speaker only; no member with tags ran.

## needs (for integration or other builders)

- New env names for `docs/settings.toml` and the census docs: `BARO_FUSE_USER_DIR`, `BARO_FUSE_RUN_DIR`, `BARO_XBRIDGE`
  (and `BARO_HID` for t3 and t4); `X0_BIN`, `X0_BASE_BIN`, `X0_WORK`, `X0_RECEIPTS`, `X0_PRIORITY` are x0-check knobs.
- `serve/src/ollama.rs` and `serve/src/embeddings.rs` each gained one match alternative (`Event::Hid`); their exhaustive
  matches over `Event` do not compile without it, and the spec makes `Event` gain `Hid`. Not files t1 owns.
- t4 (spark): either implement int8 KV in spark.mojo or make the comptime check refuse `int8`; add `kv` to the spark ready
  line. With a working int8 build the Llama-3.1-8B engine is about 7.8 GiB and `qwen-llama` fits (Ornith 14186 + 7812 MiB,
  admission needs 1 GiB of margin, desktop 0.9 to 1.8 GiB).
- Spec section 8 table is wrong for Ornith (8.9 GB estimated, 13.85 GiB measured) and for Llama f32 (10.2 estimated, 10.87
  GiB measured); `pack-fit` does not model the window buffers.
- Lesson for `docs/rules.md` / SINDEX: an engine compile flag that the build accepts is not evidence the path exists
  (spark `BARO_KVQ=int8`); run one chat prompt by hand through every engine build before it becomes a member.
- Lesson: `set -o pipefail` plus a `for ... do [ test ] && echo; done | sort` aborts the script when the last glob match fails
  the test (the drm `card*` glob matches connector entries).
