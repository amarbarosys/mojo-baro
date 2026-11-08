## VERDICT
PASS · serve/ crate (baro-serve + router): request path read (engine worker, protocol, stream accumulators, Detok); every change gated by `~/iTools/rust/rust-verify/rust-verify.sh -p baro-serve --offline` (check + clippy -D warnings + nextest, debug), final release build/test/clippy rerun against the baseline.
commits: 7 (6 code/test, 1 docs rule) + 1 Brain note · deleted LOC: 39 (submit_latent) · bugs fixed: 0 reported as correctness bugs (the O(n^2) Detok is a perf defect)
memory wins:
- Streaming Acc: 300k tokens x 20 top_logprobs, peak RSS 118 MB -> 7.4 MB, 0.31 s -> 0.21 s
- Detok::push: 16384-token stream 10.9 s (9.1-11.1) -> 17 ms; 4096 tokens 0.69 s -> 4 ms; same bytes out
- parse_line with top_logprobs: 5.3 us -> 1.5 us per line (wall only, heap bytes not measured)
stale candidates: serve/src/handoff.rs (`mod handoff`, only its own tests call it; named in docs/STATE.md:81 and docs/releases/v0.1.0.md:96 as "fit, not served"); `Event::Latent` fields latent_id/tokens (never read, kept: the worker still routes engine latent lines); unread wire fields in ollama.rs/audio.rs/main.rs ChatMsgIn.tool_call_id behind `#[allow(dead_code)]` (client request shape, kept)
open risks: (1) protocol.rs was edited, not only read: `parse_line` got a typed fast tier; the wire shapes and `Request` serialisation are untouched, and a test pins the old Value-path results (incl. malformed-entry drop), but a Mojo-side owner should know. (2) Detok trims its window only when the tail's decode is a suffix of the window's decode; verified step-by-step against the old algorithm on the Qwen byte-level tokenizer (pack-kq) only, not on a SentencePiece/Metaspace pack. Non-concatenative decoders fall back to the old growing window, so output stays correct, but I did not run one. (3) No engine/GPU run: no live-server check of SSE with a real engine; the SSE path is covered by a synthetic channel test. (4) Timings were taken while the box was loaded by the other lane (load average up to 70 at the end); ratios are far above noise, absolute numbers are not.

skills read: ~/Brain/Skills/own/rust-memory-optimization/SKILL.md (as ordered by wSN:p1; read in full, note its frontmatter name is `memory-optimization`), memory-optimization/SKILL.md, lanes/SKILL.md and ops/SKILL.md (hubs, rules.md files not read beyond lanes #1-#20), batched-refactor-sweeps/SKILL.md. Edit gate used after every change: ~/iTools/rust/rust-verify/rust-verify.sh.
Common brief Read-first line re-read: "memory-optimization (the contract), lanes and ops (rules you must follow), batched-refactor-sweeps".

## Baseline vs final
Commands, in `serve/`, each under `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`, logs in `.work/rsmemopt/`:

| step | baseline (b1ca7fd) | final (9516fe9) |
|---|---|---|
| `cargo build --release` | rc 0, 0 warnings | rc 0, 0 warnings |
| `cargo test --release`, no pack in worktree | baro-serve bin: 100 passed, 1 FAILED (`wire_test::every_p0_body_renders_through_the_chat_template`: `.work/ailab/pack-kq/tokenizer.json` not found in this worktree); cargo stopped, router tests did not run | baro-serve bin: 102 passed, 3 FAILED (same wire_test + my 2 new Detok tests, same missing-file cause) |
| `cargo test --release`, `BARO_WIRE_PACK=<main>/.work/ailab/pack-kq` | not run in release; rust-verify (debug) 121/121 | 105 passed + router 20 passed = 125, 0 failed |
| `cargo clippy --release -- -W clippy::all -W clippy::large_enum_variant` | rc 0, 0 warnings | rc 0, 0 warnings |
| rust-verify -p baro-serve --offline | PASS 121 tests | PASS 125 tests |

The only red is environmental (this worktree has no `.work/ailab/pack-kq`); it stays red without `BARO_WIRE_PACK`.

## Commits
1. 367f56b `refactor(serve): delete unused Engine/EnginePool::submit_latent` -- `git grep -n submit_latent`: two definitions + the pool wrapper calling the engine one, nothing else (no script, doc, Mojo, test). Removed `#[allow(dead_code)]` probe: all 18 suppressions removed and rustc re-run gave 17 warnings; only this item was dead code with no external shape. Event::Latent and Request.latent_* stay (wire).
2. 03811ed `perf(serve): streams stop retaining and cloning per-token logprobs` -- `Acc::take` now stores tokens only; `collect` pushes its own logprobs; `sse_stream` moves top_logprobs instead of cloning; finish chunk `mem::take`s tokens (sse + ndjson). Hot path: Acc::take per streamed token. before 0.31 s / 118 MB, after 0.21 s / 7.4 MB; input: new test `sse_tests::sse_stream_delivers_every_token_with_its_logprobs`, BARO_SSE_N=300000 x 20 top, release, 3 runs each. The gate caught an unused binding in ollama.rs on the first try.
3. a419118 `refactor(serve): test-only helpers are cfg(test)` -- `read_pack_sha256`, `Registry::new` called only from tests; two suppressions removed.
4. 97c9aa8 `perf(serve): parse sampled-token lines with top_logprobs without a Value tree` -- typed `LpTokLine` tier before the Value path; anything it rejects falls through unchanged. 5.20-5.30 us -> 1.50-2.31 us per line (median 5.3 -> 1.5). Test pins equal results incl. the malformed-entry drop.
5. 79d8898 `perf(serve): streaming detokenizer decodes a window, not the whole prefix` -- `Detok::push` was O(n^2) per stream (16384 tokens: 9.1-11.1 s on the async worker). Window of recent ids, trimmed to 8 only when `full.ends_with(decode(tail))`. Test compares every step against the old algorithm on 3000 mixed tokens (prose, code, CJK, accents, ZWJ emoji): identical. before/after 10.9 s -> 17 ms, 0.69 s -> 4 ms; same bytes (43041 / 10794).
6. 926e678 `test(serve): Detok tests fail without the pack tokenizer instead of skipping`.
7. 9516fe9 `docs(rules): a test that needs an external file panics, never skips` (the trap I hit: a skipped test printed ok and my timing run printed nothing).

## Measured, no change
- `size_of`: Event 72 B (serde_json `Value` in `Ipc`), EngineMsg 56 B (already boxed, asserted <= 56), Request 488 B, Job 496 B, DoneStats 248 B (boxed in both enums), Limits 64 B. Boxing Event::Ipc would give ~56 B per queued token event; only matters when a consumer lags; under the 5% rule, skipped. Request/Job: one per request, cold.
- Worker loop (engine.rs): line_buf already reused; `Request::line` one String per request; fine.
- Non-test `unwrap`/`expect`: all are fixed-size slice conversions in state.rs/checkpoints.rs.

## Not touched (out of scope per the common brief)
Mojo files, `grammar/`, `expert_tier.mojo`, vendored dirs, IPC layouts (`ipc_fork.rs`, `fork_target.rs`, `handoff.rs` untouched), wire formats.
