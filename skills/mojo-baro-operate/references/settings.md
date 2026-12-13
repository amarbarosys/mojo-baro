# Settings reference

Source for every row: docs/settings.toml. Basic settings are those with `level = "basic"` (settings.toml, per `[[setting]]`). The face shows them by default (face/settings.mojo:159).

This file lists the basic settings only. Every setting, with its summary, default, range and help, is on the browser settings page (gear button on the server's address; search finds any key) and in docs/settings.toml. The page saves and applies through `POST /v1/settings`, and `tools/baro-settings.sh serve-supervised` relaunches the server: docs/settings-api.md. The same list is behind `docs/OPERATE-AUDIT.md`.

## Basic settings

One line each: key, group, default, restart needed, summary (docs/settings.toml).

- `sampling.temperature`: sampling, default 0.0, no restart. Randomness of the draw; 0 is greedy.
- `sampling.top_p`: sampling, default unset, no restart. Keep the smallest token set whose probability sums to p.
- `sampling.top_k`: sampling, default unset, no restart. Sample only from the k most likely tokens.
- `sampling.max_tokens`: sampling, default 16000, no restart. Most tokens one answer may generate.
- `chat_template_kwargs.enable_thinking`: sampling, default true, no restart. Let the model think before it answers; the chat shows the thinking block folded.
- `BARO_DEFAULT_TOP_K`: sampling, default unset, restart. Top-k for requests that leave it out.
- `BARO_DEFAULT_TOP_P`: sampling, default unset, restart. Top-p for requests that leave it out.
- `BARO_DEFAULT_MIN_P`: sampling, default unset, restart. Min-p for requests that leave it out.
- `BARO_KVQ`: engine, default f32, restart. KV cache dtype: f32, or int8 (dense only).
- `BARO_TMAX`: engine, default 16384, restart. Context window the KV pool is sized for, in tokens.
- `BARO_MEGA`: engine, default true on dense (0 on MoE), restart. Persistent megakernel.
- `BARO_PREFILL`: engine, default true, restart. Batched prefill, up to `BARO_PREFILL_C` rows per chunk.
- `BARO_SPEC`: engine, default true on dense, restart. Speculative decoding with the model's MTP draft head.
- `BARO_TIER`: engine, default unset, restart. Experts in host RAM with this many cached per layer in VRAM (64 is 5.2 GB).
- `BARO_SEQS`: engine, default 1, restart. Sequences in flight on one engine.
- `BARO_PACK`: model, default `.work/moe-w1/pack`, restart. Weight pack directory the engine loads.
- `BARO_CACHE`: model, default `~/.cache/baro`, restart. Directory for compiled engines, manifests and packs.
- `BARO_POOL`: front, default 1, restart. Number of engine processes `baro-serve` spawns.

Source: docs/settings.toml basic rows.

## Presets

Eight presets, three groups. Each line gives the name, group and the values it stages (docs/settings.toml `[[preset]]`).

- **Fast** (speed): `BARO_SPEC` on, `BARO_SPEC_K` 2, `BARO_MEGA` on, `BARO_PREFILL` on, `BARO_TMAX` 16384, temperature 0.0.
- **Balanced** (speed): startup default. `BARO_SPEC` on, `BARO_SPEC_K` 2, `BARO_KVQ` f32, `BARO_MEGA` on, `BARO_PREFILL` on, `BARO_TMAX` 32768, temperature 0.7, top_p 0.9.
- **Quality** (speed): exact path. `BARO_SPEC` off, `BARO_KVQ` f32, `BARO_TMAX` 32768, temperature 0.0. Quality gain unmeasured.
- **Chat** (task): temperature 0.7, top_p 0.9, max_tokens 16000. Values are a convention, unmeasured.
- **Code** (task): temperature 0.2, top_p 0.95, max_tokens 16000. Values are a convention, unmeasured.
- **Reasoning** (task): thinking on, temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, max_tokens 16000.
- **Low VRAM** (fit): `BARO_KVQ` int8, `BARO_TMAX` 16384. Check with `pack-fit` before applying.
- **Long context** (fit): `BARO_KVQ` int8, `BARO_TMAX` 131072, `BARO_SPEC` on, `BARO_MEGA` on.

Caution for both fit presets: `BARO_KVQ` is a build flag (`-D`). Through the settings page Apply, `tools/baro-settings.sh` passes it as a `-D` flag (`BARO_EXTRA_DFLAGS` in `tools/baro`, the same place a profile's `[build]` flags go) and the engine is rebuilt in its own cache slot. `env BARO_KVQ=int8 tools/baro serve MODEL` passes it as an environment variable, which does nothing. After applying, read the KV type back from `GET /v1/settings` `engine.kv`; `GET /health` `limits.tmax` shows the window. The profile route (`profiles/turbo27b-coder.toml`) works too.

## Do not enable

Each line gives the reason and where it is stated. The full list with sources is in SKILL.md under "What NOT to turn on".

- q4x MTP verify window (FAILS, docs/CAPABILITIES.md, "q4x MTP verify window").
- `BARO_PF_ATT`, `BARO_PF_SSM` on MoE prefill (FAIL identity, docs/CAPABILITIES.md, "WMMA attention and the dense chunk scan in MoE prefill").
- A requantised q4 pack of a Q4_K_M model (FAILS, 92.97% agreement, README.md, "Decode against llama.cpp").
- `BARO_NGRAM` on MoE (slower, docs/CAPABILITIES.md, "MoE prompt-lookup (ngram) speculation").
- `BARO_MEGA_WIN`, `BARO_DOT` (default off, docs/CAPABILITIES.md, the `BARO_MEGA_WIN` and `BARO_DOT` entries).
- `presence_penalty`, `frequency_penalty` (inert; docs/operate-capabilities.toml, penalties).
- Mojo front (experimental; docs/operate-capabilities.toml, mojo-front).
- `BARO_CERT` as a default (decode ratio 1.023; docs/operate-capabilities.toml, cert).
- `BARO_SHARED_EXP` (3.6x exp cost; docs/CAPABILITIES.md, "Shared exp/log/rsqrt/sin/cos").
- `tool_choice: auto` as a tool filter (does not restrict names; docs/operate-capabilities.toml, tools).
- CPU engine for speed (6 to 7 tok/s; docs/operate-capabilities.toml, cpu).

## Features lane settings

Added 2026-12-02 (docs/features.md has one section with a curl example per feature). All have `level = "advanced"` and `status = "experimental"`; none is a default except the ones whose default says so. A request field never needs a restart; an environment knob does. Engines refuse a field they do not implement with an error line that names it. Each entry's help text in docs/settings.toml says what it costs and which engines refuse it; a claim with no receipt says "unmeasured".

- `sampling.logit_bias`: request field, default `unset`, no restart. Add a fixed bias to chosen token ids before the draw; -100 bans a token.
- `sampling.typical_p`: request field, default `1.0`, no restart. Locally typical sampling: keep the tokens whose surprise is closest to the entropy, until mass p. 1 = off.
- `sampling.top_n_sigma`: request field, default `0.0`, no restart. Drop tokens more than n standard deviations below the best logit. 0 = off.
- `sampling.dynatemp_range`: request field, default `0.0`, no restart. Temperature moves within temperature +- range by the entropy of the row. 0 = off.
- `sampling.dynatemp_exponent`: request field, default `1.0`, no restart. Curve of the entropy to temperature map for dynatemp_range; above 0, default 1.
- `sampling.dry_multiplier`: request field, default `0.0`, no restart. DRY repetition penalty strength; 0 = off.
- `sampling.dry_base`: request field, default `1.75`, no restart. How fast the DRY penalty grows with the repeated length; at least 1, default 1.75.
- `sampling.dry_allowed_length`: request field, default `2`, no restart. Repeats up to this many tokens are free of the DRY penalty; default 2.
- `sampling.dry_penalty_last_n`: request field, default `-1`, no restart. How many recent tokens DRY looks back over; -1 = the whole request, cap 4096.
- `sampling.dry_sequence_breakers`: request field, default `unset`, no restart. Strings that restart the DRY match; default newline, colon, quote and asterisk.
- `sampling.xtc_probability`: request field, default `0.0`, no restart. Chance per token that XTC removes the top choices to force variety; 0 = off.
- `sampling.xtc_threshold`: request field, default `0.1`, no restart. Probability above which a token counts as a top choice for XTC; 0 to 0.5, default 0.1.
- `sampling.psv_scale`: request field, default `0.0`, no restart. Fusion: size of a fixed random bias added to this member's logits; 0 = off.
- `sampling.psv_seed`: request field, default `0`, no restart. Fusion: seed of this member's fixed random bias; give each member another.
- `sampling.dola_layer`: request field, default `-1`, no restart. Contrast the last layer with this earlier layer (DoLa); -1 = off.
- `sampling.dola_alpha`: request field, default `1.0`, no restart. Weight of the early layer in DoLa; default 1.
- `sampling.dola_beta`: request field, default `0.1`, no restart. DoLa keeps tokens with at least this fraction of the best final probability; default 0.1.
- `sampling.regex`: request field, default `unset`, no restart. Force the whole reply to match this regular expression (alias guided_regex).
- `sampling.jump_forward`: request field, default `unset`, no restart. Append tokens a grammar forces without a draw; default follows BARO_JUMP_FORWARD.
- `sampling.draft`: request field, default `auto`, no restart. Where speculative drafts come from: auto, mtp, ngram, suffix or off.
- `sampling.think_budget`: request field, default `0`, no restart. Close the thinking span after this many tokens; 0 = no cap.
- `sampling.think_entropy`: request field, default `0.0`, no restart. Close thinking after a run of tokens below this entropy (nats); 0 = off.
- `sampling.think_entropy_run`: request field, default `24`, no restart. Length of the low-entropy run that closes thinking; default 24.
- `sampling.priority`: request field, default `5`, no restart. Queue order, 0 to 9, higher first; a higher request may park a lower one.
- `sampling.lora`: request field, default `unset`, no restart. Adapters to apply, by name loaded with BARO_LORA; up to 4, scale -4 to 4.
- `sampling.n`: request field, default `1`, no restart. How many replies to return; each runs with its own seed.
- `sampling.best_of`: request field, default `unset`, no restart. Generate this many replies and return the n best by mean token logprob; default = n.
- `sampling.sc_n`: request field, default `0`, no restart. Sample this many answers and return the majority one; 0 = off, else 2 to 8.
- `sampling.sc_extract`: request field, default `last_line`, no restart. How the voted answer is read from a reply: last_line, last_number, boxed or regex:<group>.
- `sampling.cascade`: request field, default `false`, no restart. Small model drafts, a big model takes over where the small one is unsure.
- `sampling.cascade_threshold`: request field, default `0.5`, no restart. Token probability below which the big model takes over; default 0.5.
- `sampling.cascade_span`: request field, default `8`, no restart. Tokens the big model writes per hand-over; default 8.
- `BARO_SUFFIX`: env, default `false`, restart. Draft from a suffix index of earlier outputs.
- `BARO_SUFFIX_MIN`: env, default `4`, restart. Shortest context match that may draft.
- `BARO_SUFFIX_TOKENS`: env, default `1000000`, restart. Corpus cap in tokens; the newest are kept.
- `BARO_SUFFIX_FILE`: env, default unset, restart. Corpus file, loaded at start and appended per request.
- `BARO_JUMP_FORWARD`: env, default `true`, restart. Append grammar-forced tokens without a draw.
- `BARO_THINK_BUDGET`: env, default `0`, restart. Think-token cap for requests that send none; 0 = no cap.
- `BARO_PREEMPT`: env, default `true`, restart. A higher priority request may park a lower one (BARO_SEQS).
- `BARO_YARN_FACTOR`: env, default `unset`, restart. YaRN context factor on spark models; unset = the pack value, else 1.
- `BARO_YARN_ORIG_CTX`: env, default `unset`, restart. Context the model was trained on; unset = the pack value.
- `BARO_KV_EVICT`: env, default `off`, restart. KV eviction when the window is full: off, snap, recent or random (bench only).
- `BARO_KV_SINK`: env, default `4`, restart. First tokens that are never evicted (attention sinks).
- `BARO_KV_EVICT_KEEP`: env, default `0.5`, restart. Fraction of KV rows kept by one eviction.
- `BARO_KV_EVICT_WINDOW`: env, default `32`, restart. Steps before an eviction that score the rows.
- `BARO_LORA`: env, default unset, restart. LoRA packs loaded at start as name=path,... (max 4).
- `BARO_DISK_CACHE`: server-env, default `false`, restart. Save a prefix checkpoint to disk after long chat prompts.
- `BARO_DISK_CACHE_MIN`: server-env, default `1024`, restart. Shortest prefix (tokens) worth saving.
- `BARO_DISK_CACHE_TTL_S`: server-env, default `604800`, restart. Lifetime of an auto-saved checkpoint, in seconds (default 7 days).
- `BARO_DISK_CACHE_EVERY_S`: server-env, default `60`, restart. Minimum seconds between two auto-saves.
- `BARO_ENERGY`: server-env, default `true`, restart. Sample board power and report joules per token in timings.
- `BARO_POWER_PATH`: server-env, default unset, restart. hwmon power1_average file to read; unset = auto-detect the biggest AMD card.
- `BARO_POWER_MS`: server-env, default `100`, restart. Power sample interval in milliseconds.
- `BARO_BATCH_DIR`: server-env, default unset, restart. Where /v1/batch jobs keep files and state; unset = $HOME/.cache/baro/batch.
- `BARO_BATCH_CONC`: server-env, default `unset`, restart. Batch requests in flight; unset = the --parallel width.
- `BARO_RERANK_MODEL`: server-env, default unset, restart. Cross-encoder directory for /v1/rerank; unset = embedding cosine.
- `BARO_CORS_ORIGINS`: server-env, default unset, restart. Exact origins allowed to call the API from a browser (comma list); unset = none.
- `BARO_CASCADE_ENGINE`: server-env, default unset, restart. Engine binary of the big model for the cascade field.
- `BARO_CASCADE_PACK`: server-env, default unset, restart. Pack of the big model for the cascade field.
- `BARO_MAX_N`: server-env, default `8`, restart. Upper bound of n, best_of and sc_n.
- `BARO_TEST_KV`: env, default unset, restart. test_spark_feat: KV dump file (a BARO_SP_BYTES dump of a real spark run) the eviction kernel test reads.
- `BARO_TEST_PACK`: env, default unset, restart. test_spark_feat: spark pack directory that goes with BARO_TEST_KV.
