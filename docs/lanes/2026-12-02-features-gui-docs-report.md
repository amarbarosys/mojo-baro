# Features lane, T5 gui-docs: report (2026-12-02)

Builder T5 in worktree `lane-features`. Skills loaded: design-hub, mojo-baro, mojo-dev, dev-practice-hub, writing-hub.
code-reuse find (token heatmap, SSE compare panel in plain JS) returned only vendored React code: none fits.
Commits (all by pathspec): `4fb4210` (six GUI files), `c5fd00a` and `71a0c27` (settings), `f9515aa` (item 14),
`c7137e3` (GUI fixes found on the real engine), `34bae66` (run-tests rows), `81fbb45` (docs, receipts), `4f8b165` (capability rows).

## Done checks (command, result)

1. Browser, amarbaro-devtools, snapshot-built baro-serve (`.work/feat/gui/cargo`, HEAD `1e13247` plus the wiring) with the real
   dense engine (`.work/engine` + `.work/engine-pack-q4`, BARO_TMAX 16384, via `gpu-wait run --shared --vram 11`):
   - heatmap: a chat reply is coloured per token; hover on token 5 lists the top 5 alternatives with probabilities
     (31%, 7.9%, 7.2%, 6.1%, 5.2%) and an entropy bound: `exchange/receipts/features/gui/heatmap-hover.png`. PASS.
   - confidence badge: "conf 0.49" in red on a T=1 reply, "conf 1.00" on a T=0 reply, lowest token and count under 0.5 shown. PASS.
   - compare: one prompt to A and B, two columns with TTFT, tok/s and J/tok per column
     (A 60 ms 158.8 tok/s 0.809 J/tok, B 403 ms 236.4 tok/s 5.209 J/tok): `compare-two-columns.png`. Cross-origin B
     (page on `localhost:18431`, B `127.0.0.1:18431`, server started with `--cors-origin http://localhost:18431`): both columns done.
     A closed port prints the exact BARO_CORS_ORIGINS line: `compare-cors-hint.png`. PASS.
   - steering: preset saved, request body read from the network log carries `"steer":{"bank":...,"layer":12,"row":3,"scale":2.5}`
     plus `logprobs:true, top_logprobs:5`: `steer-request-network.json`, `steer-panel.png`. PASS. The server answered normally
     (no BARO_STEER_SERVE, no real bank file), so the effect of a steer on the engine is UNVERIFIED.
   - phone width 390 px: no horizontal scroll, tap shows the tooltip: `phone-heatmap-tap.png`. PASS.
   Caveat on what was looked at: the snapshot binary embeds the first committed `boot.js`, which crashed (see mistakes). The
   screenshots of heatmap, confidence, compare and steering come from the committed files (`c7137e3`) served by a static server
   with a proxy to the real server (same files, no embedding); the cross-origin compare ran the committed compare.js imported into the
   real server's own page. The integrator repeats the look on the lane tree (design 7.4).
2. `.work/feat/gui/test_anthropic`: `PASS 171/171` (cache_control cases, oracle rows, socket case); a mutant that zeroes
   cache_creation fails 13 checks. `test_http`: `PASS 434/434` after the oracle rows got `prompt_tokens_details` (it failed 16 before).
   Receipts: `test_anthropic.txt`, `test_http.txt`. Real POST twice to baro-front: `bench/feat/gui/anthropic-check.sh` under `gpu-wait` (baro-front `.work/feat/gui/baro-front`, real dense engine, BARO_TMAX 16384, system block of about 3100 tokens with cache_control, max_tokens 16000, engine stdout tee'd): `PASS`. Call 1 usage `cache_creation_input_tokens 3088, cache_read 0`; call 2 `cache_read_input_tokens 3072, cache_creation 16, input 0`; the engine's own done lines say `cached` 0 and 3072: equal. Curl outputs and the engine log: `messages-call1.json`, `messages-call2.json`, `engine-cached.txt`, `engine-done.log`, `anthropic-check.txt`. PASS. Note: the restored 3072 is the last checkpoint at or before the breakpoint (3088), so 16 tokens are still prefilled and reported as creation. Earlier attempt of the same script died with the engine OOM while other lanes held the card (script now exits on engine_dead).
3. `.work/settings-check --toml docs/settings.toml`: no schema error; only three lines remain: `BARO_DISK_CACHE_MIN`, `BARO_DISK_CACHE_TTL_S`,
   `BARO_DISK_CACHE_EVERY_S` "not read by the code" (T4's `diskcache.rs` reads them through `knob("BARO_X", ..)`, the gate looks for
   `env::var("BARO_X"`). Everything else the other builders landed is read. `.work/settings-check --readme`: table unchanged.
   The binary must sit at `<root>/.work/settings-check` (it finds the repo from its own path), not under `.work/feat/gui/`.
4. `docs/features.md`: one section with a curl example per feature (not one per setting; the settings are in the list below).
   `operate-audit --check`: PASS. `docs-check`: UNVERIFIED (`tools/docs-check.mojo` does not exist in this tree).

## Settings keys added (62, for lane settings' GUI generator)

sampling.logit_bias, sampling.typical_p, sampling.top_n_sigma, sampling.dynatemp_range, sampling.dynatemp_exponent, sampling.dry_multiplier, sampling.dry_base, sampling.dry_allowed_length, sampling.dry_penalty_last_n, sampling.dry_sequence_breakers, sampling.xtc_probability, sampling.xtc_threshold, sampling.psv_scale, sampling.psv_seed, sampling.dola_layer, sampling.dola_alpha, sampling.dola_beta, sampling.regex, sampling.jump_forward, sampling.draft, sampling.think_budget, sampling.think_entropy, sampling.think_entropy_run, sampling.priority, sampling.lora, sampling.n, sampling.best_of, sampling.sc_n, sampling.sc_extract, sampling.cascade, sampling.cascade_threshold, sampling.cascade_span, BARO_SUFFIX, BARO_SUFFIX_MIN, BARO_SUFFIX_TOKENS, BARO_SUFFIX_FILE, BARO_JUMP_FORWARD, BARO_THINK_BUDGET, BARO_PREEMPT, BARO_YARN_FACTOR, BARO_YARN_ORIG_CTX, BARO_KV_EVICT, BARO_KV_SINK, BARO_KV_EVICT_KEEP, BARO_KV_EVICT_WINDOW, BARO_LORA, BARO_DISK_CACHE, BARO_DISK_CACHE_MIN, BARO_DISK_CACHE_TTL_S, BARO_DISK_CACHE_EVERY_S, BARO_ENERGY, BARO_POWER_PATH, BARO_POWER_MS, BARO_BATCH_DIR, BARO_BATCH_CONC, BARO_RERANK_MODEL, BARO_CORS_ORIGINS, BARO_CASCADE_ENGINE, BARO_CASCADE_PACK, BARO_MAX_N, BARO_TEST_KV, BARO_TEST_PACK

All `level = "advanced"`, `status = "experimental"` (the two test knobs `bench-only`), every request field a `sampling.<name>`, env rows mirrored in
`docs/settings-template.toml`. Also changed: `sampling.fuse_mode` max 3 -> 4, `BARO_NGRAM` models and text (dense), `BARO_RERANK_MODEL` text (501).
The commit message of `c5fd00a` says 58; the true count is 60 design rows plus 2 test knobs.

## Files edited outside the owned list

- `serve/front/http.mojo`: two call sites pass `call.cache_break` (message_response, MessageStream). Nobody else owned it.
- `docs/operate-capabilities.toml`, `docs/OPERATE-AUDIT.md`, `skills/mojo-baro-operate/references/capabilities.md`: the skill's capability
  reference is generated from the toml by `tools/operate-audit`; six rows added, files regenerated.
- `serve/front/testdata/http-oracle.jsonl`: only owned in the table as `testdata/**`; 16 usage objects got the key Rust now emits.

## UNVERIFIED and not done

- `docs/KERNELS.md` NOT regenerated: T3's `kernels/spark_feat.mojo`, `serve/lora.mojo`, `serve/kv_evict.mojo` are untracked and
  `spark_kernels.mojo`, `slens_kernels.mojo`, `spark.mojo` are modified in the tree. Build: `mojo build --target-accelerator gfx1100 tools/kernel-census.mojo -o .work/kernel-census`
  then `./.work/kernel-census` and commit `docs/KERNELS.md`. `kernel-census --check` today reports ORPHAN `amar_logit_softcap` (T1: no caller).
- run-tests rows for `test_logit_shape` and `test_fuse_psv`: build lines copied from their docstrings, not run by me. `test_spark_feat` has no row (untracked).
- Spark-side features in the docs (YaRN, KV eviction, LoRA) are marked "not landed".
- The Lab's `sc_n` agreement badge reads `baro.self_consistency.agreement` from the T4 code (`multi.rs:107`), never seen live.
- Settings help text: speed and quality claims say "unmeasured" unless the lane's own report has the number.

## needs (files of others)

- T4: `sw.js` `CACHE` name must change with every edit of `serve/web/feat/*`; `c7137e3` edited `boot.js`, `heatmap.js`, `confidence.js` after `dcfaa74` chose "baro-shell-v5-feat": bump it (v6) before the merge, or a browser that cached v5 keeps the crashing boot.js.
- T4: `diskcache.rs` should read its knobs with the literal `env::var("BARO_DISK_CACHE_MIN"` so the settings gate passes.
- T4: `app.js` `sendMessage` pushes the user message into `conversation` and `buildMessages` appends it again: every chat request carries the last user turn twice (seen in the network log, pre-existing).
- T1: `amar_logit_softcap` is an orphan for the kernel census (needs a caller or a test).
- Observation for the front/engine owners: `usage.completion_tokens` was 46 for a reply of 11 tokens at T=0 (the stop id is checked once per decode window and the tokens after it are counted), which inflates tok/s in the compare columns (158 vs 236 for the same text).

## Mistakes (what broke -> rule)

- Lab tab select ran before the tabs were in the document (getElementById null), so no Lab button -> look at a built page before the second feature; a panel never reads its own DOM by id before it is attached.
- Streamed text assumed to belong to its token; the server holds text back (tool-call and think split), so the first real reply had no tokens -> a stub server copies the real wire (here it copied the shape, not the delay); read one real stream before writing the consumer.
- `test_http` oracle (captured from the Rust front) went stale when the Rust usage gained `prompt_tokens_details` -> a change to a shared response shape runs both oracles, and the oracle is patched by the key the other front emits, not regenerated with machine-dependent energy numbers.
- `gpu-wait` GPU room held mojo builds of CPU-only code for 40 minutes -> use `--room cpu` for CPU builds.
- The engine OOMed when other lanes held the card, the first Anthropic check died with a dead engine and waited 600 s -> the check script should exit when /health says engine_dead.
