# Lane features: design (2026-12-02)

Lane `lane-features`, worktree `/home/mario/Projects/mojo/mojo-baro-lanes/features`, base `652dcfd`.
Ask: "the all set" (items 1 to 29 of the brief). This file is the contract for the five builders
(T1 sample, T2 loop, T3 spark, T4 front, T5 gui-docs) and for the integrator. A builder that must
deviate writes the deviation in its report; nobody but the architect edits this file.

All line numbers were read on `652dcfd` in this session. `E` = `serve/engine.mojo`, `W` = `serve/window.mojo`,
`SP` = `serve/spark.mojo`, `P` = `serve/serve_proto.mojo`, `M` = `serve/src/main.rs`, `PR` = `serve/src/protocol.rs`.

## 0. What exists, what is absent (verified, not assumed)

Absence proof: `grep -rniE` over `serve kernels grammar` for each name returned no code hit (run 2026-12-02).

| # | Item | State on 652dcfd | Owner |
|---|---|---|---|
| 1 | logit_bias, typical_p, top-n-sigma, dynatemp | absent (no hit for `logit_bias\|typical_p\|n_sigma\|dynatemp`) | T1, spark hook T3 |
| 2 | DRY, XTC | absent | T1, spark hook T3 |
| 3 | prompt-lookup on dense | MoE only: `E:1926` (spec_env), proposal `E:2827-2852`, `serve/ngram.mojo:4` | T2 (+ one line W-3 by T1) |
| 4 | jump-forward grammar decode | absent; `Matcher` has `fill_mask` and `accept` only (`grammar/matcher.mojo:53,79`) | T2 |
| 5 | `regex` field | absent as a field; regex matchers exist for tool names (`serve/grammar_rt.mojo:52`, `E:1254-1281`) | T2 engine, T4 front |
| 6 | n > 1, best_of | absent; every response has one choice (`M:1312`, `M:2256`) ; rows already draw per row with own seed (`serve/rows.mojo:379-382,403-406`) | T4 |
| 7 | self-consistency | absent | T4 |
| 8 | thinking budget | absent (only `enable_thinking`, `M:2133`) | T2 engine, T4 front |
| 9 | logit PSV | absent; fuse modes 0 to 3 exist (`kernels/fuse.mojo:66-83`, `P:406-425`). PSV = per-member fixed random logit bias, then a vote (source: Brain `2026-11-30-fusion-possibilities.md` C18, paper claim not re-read here) | T1 |
| 10 | DoLa | absent | T1 (dense and MoE launch path) |
| 11 | token cascade | absent | T4 |
| 12 | SuffixDecoding | absent | T2 |
| 13 | disk prefix cache | PARTLY EXISTS: registry reloads sidecars from disk on every lookup (`serve/src/checkpoints.rs:411-441`), longest-prefix auto restore on chat (`M:2194-2203`). Missing: nothing writes a checkpoint unless asked (`checkpoint:true` or `POST /v1/checkpoints`), default dir is `.work/checkpoints` (`checkpoints.rs:382`), which is not storage | T4 |
| 14 | Anthropic cache_control, cached_tokens | `usage.baro.cached_tokens` exists (`M:912`, `serve/front/api.mojo:751`); `/v1/messages` lives only in the Mojo front (`serve/front/http.mojo:281`); no cache_control parsing; the Mojo front produces no ckpt hints (`serve/front/api.mojo:46`) | T5 (Mojo front), T4 (OpenAI usage field) |
| 15 | YaRN in spark | absent in spark (rope kernels `SP:190-206`, per-dim factor table hook `SP:442`); qwen35 has it (`serve/model_qwen35.mojo:17-24`, `kernels/attn.mojo:380`, host form `cpu/ops.mojo:77`) | T3 |
| 16 | attention sinks + SnapKV | absent | T3 |
| 17 | /metrics | EXISTS `M:347`. Skipped | |
| 18 | J/token in timings | absent in serve; method exists as a bench script (`bench/energy-run.sh:17-18`) | T4 |
| 19 | /v1/responses | EXISTS `M:326`. Skipped | |
| 20 | /v1/batch | absent | T4 |
| 21 | priority + preemption | absent; admission is FIFO (`E:1542-1584`) | T2 engine, T4 forwards |
| 22 | multi-LoRA | absent in the engines | T3 (spark engine) |
| 23 | /v1/rerank | absent; embed sidecar exists (`serve/src/embed.rs:103,147`) | T4 |
| 25-28 | GUI heatmap, compare, steering presets, confidence | absent in `serve/web` | T5 (new files), T4 (wiring) |
| 29 | Gemma 3/4, Mistral, Phi-4 | Gemma-4-E2B has its own engine `serve/gemma4.mojo` (greedy only: line 10 "sampling fields parsed, not used"). On disk: only `~/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf`. No Gemma 3, Mistral or Phi-4 weights on disk (only vocab-only `ggml-vocab-*.gguf` under `~/Models/llama.cpp/models`): SKIPPED by the no-download rule | T1 (gemma4 sampling + serve) |
| 30 | audio | EXISTS `M:331`. Skipped | |

## 1. Live state checked this session

| Thing | Read | Result |
|---|---|---|
| baro-serve, engines | `ss -ltnp`, `pgrep -af` | none running. Every HTTP check starts its own server |
| gpu-wait | `gpu-wait --help`, `gpu-wait list` | works; one foreign job running (AssetsHQ); cap 2 HIP processes |
| VRAM | `/sys/class/drm/card1/device/mem_info_vram_used` | 3.95 GB of 25.75 GB used at the read; measure again before every engine start |
| power sensors | `stat`, `cat` | `/sys/class/drm/card1/device/hwmon/hwmon0/power1_average` mode 444, 238 W at the read; `/sys/class/powercap/intel-rapl:0/energy_uj` mode 444 |
| packs | `ls` | dense q4 `.work/engine-pack-q4` (link into the primary checkout, 6.3 GB, has `ref-tokens-64.txt`); dense kq `~/.cache/baro/ornith-1.5-9b/packs/kq`; spark bakes under the primary `.work/baro-*` (Llama-3.2-1B, Qwen2.5-7B, Qwen3-8B, Metis) |
| snapshot build tree | `git worktree add --detach .work/bt-probe HEAD` then `git worktree remove --force` | works, removed again |
| other lanes | `git worktree list`, `../xfuse/docs/design/xfuse.md:31-38` | lane xfuse owns in ITS branch: `M`, `PR`, `serve/src/engine.rs`, `E`, `W`, `serve/harness.mojo`, `serve/registry.mojo`, `SP`, `serve/gemma4.mojo`, `serve/web/{index.html,app.js,app.css,sw.js}`. Lane easy changes `tools/baro`, `README.md`, `docs/settings.toml`, `serve/src/text.rs`. Keep hooks in those files to the lines named here |
| MCP `cua-linux`, `win11` | session start | ECONNREFUSED. Not used by this lane |

## 2. Common rules for the five builders

1. Work only in this worktree. Never write through a link into the primary checkout: `.work/engine`,
   `.work/engine-pack*`, `.work/ailab`, `.work/refcache`, `.work/gguf`, `.work/front-text` and
   `serve/target/release/baro-serve` are links. Lane binaries go to `.work/feat/<task>/`. Rust builds set
   `CARGO_TARGET_DIR=$PWD/.work/feat/<task>/cargo`. Never `-o .work/engine`.
2. Mojo: `./.venv/bin/mojo` (link to the primary venv). Build to a log, `rm -f BIN` first, read the log.
   Heavy builds: `systemd-run --user --scope -q -p MemoryMax=24G`. Every `mojo build` opens the GPU:
   build when the card is quiet or under `gpu-wait run --shared --vram 1 --timeout 900 -- ...`.
3. Shared tree: other builders have half-edited files on disk. If a build fails in a file you do not own,
   build in a snapshot: `git worktree add --detach .work/feat/<task>/bt HEAD`, copy your working files into
   it (`cp --parents`), build there, `git worktree remove --force` when done. Commit small and often so
   HEAD stays buildable; never leave an owned core file broken on disk across a pause.
4. GPU runs: `gpu-wait run --timeout S --vram G -- env K=V ... cmd`; env and stdin go inside the queued
   command. Floors: `BARO_TMAX >= 16384`, `max_tokens >= 16000` (`bench/min16k.sh`). `BARO_KVQ=int8` when
   f32 KV does not fit. `pack-fit PACK --tmax N --used-gb <measured>` before a resident engine.
5. Identity rule of this lane: a change that claims no effect when off proves it: with every new field
   absent, the 20 `bench/mtp-prompts` give the same ids AND the same `path` word in the done line as the
   base binary built from `652dcfd`. A stage that is on must change something in a counted way (a
   falsifier): a silently inert parameter is a FAIL. Non-bit-exact paths use teacher-forced agreement
   (`BARO_FORCE`) with a same-arm control and a bar written to `bench/feat/<task>/prereg.md` and
   committed BEFORE the run.
6. Read-back (P1): every arm-defining parameter is echoed by the engine in the done line (section 3.3)
   and read from there by the check script, never from the command line.
7. Perf claims: frozen prediction by commit first, 20-prompt median, alternating arms, same job
   (`bench/PROTOCOL-RULES.md`). No minimum-gain bar. A miss means optimise, not drop.
8. New or edited kernel: a wavewait capture (`bench/ww.sh KERNEL ENGINE PACK OUT`), golden under
   `bench/ww-golden/`. `kernels/matmul*.mojo` and `kernels/elementwise.mojo` stay comment-free (nobody in
   this lane needs to edit them).
9. A new wire key an engine does not implement is refused by that engine with an error line that names
   the key (never silently ignored). Hints (`priority`, `jump_forward`, `draft`) are never refused.
10. Commits: conventional subject, why body, `git commit -m ... -- <paths>`, no attribution line, no em
    dash. Receipts a report cites are copied to `exchange/receipts/features/<task>/` (small text only).
11. Report: `docs/lanes/2026-12-02-features-<task>-report.md` with: done checks (command + result),
    UNVERIFIED items with what is missing, every setting added or changed, `needs` for files of others,
    mistakes as `what broke -> rule` lines (the integrator moves them to `docs/rules.md`).

## 3. Wire contract (frozen)

Path of a field: HTTP JSON body -> `SamplerFields` (`M:1089`, flattened into `ChatReq` `M:1413` and
`CompletionReq` `M:1149`) -> `protocol::SampleParams` (`PR:16`, flattened into `Request` `PR:98`) -> one
JSON line -> the engine. The settings gate reads the field list from `struct SamplerFields` with the
pattern `^    [a-z_]+: Option<` and demands one `sampling.<name>` entry per field
(`tools/settings-check.mojo:88-92,231-243`). So EVERY new request field is a `SamplerFields` member of
type `Option<..>` and its settings key is `sampling.<name>`. Absent field = byte-identical request line
(`skip_serializing_if`, as `PR:17-72`).

### 3.1 Request fields

"Engine" column: who parses the wire key. `P` = `parse_request` fills `SampleParams` (T1). `line` = the
owner parses the raw request line itself with `json_key` / `json_int` / `json_float` / `parse_str_field`
(`P:84,120,137,518`), so no builder depends on another builder's struct.

| HTTP field | Wire key and form | Type, range | Default | Engine | Stability |
|---|---|---|---|---|---|
| `logit_bias` | `"logit_bias":[[id,bias],...]` (front converts the OpenAI object `{"id":bias}`) | <= 256 pairs, bias -100..100; <= -100 bans the token | none | P | experimental |
| `typical_p` | same | float (0,1] | 1.0 = off | P | experimental |
| `top_n_sigma` | same | float >= 0 | 0 = off | P | experimental |
| `dynatemp_range` | same | float >= 0 | 0 = off | P | experimental |
| `dynatemp_exponent` | same | float > 0 | 1.0 | P | experimental |
| `dry_multiplier` | same | float >= 0 | 0 = off | P | experimental |
| `dry_base` | same | float >= 1 | 1.75 | P | experimental |
| `dry_allowed_length` | same | int >= 1 | 2 | P | experimental |
| `dry_penalty_last_n` | same | int, -1 = whole request, cap 4096 | -1 | P | experimental |
| `dry_sequence_breakers` | `"dry_sequence_breakers":["\n",":","\"","*"]` | <= 16 strings, each <= 16 bytes | the four shown | P | experimental |
| `xtc_probability` | same | float 0..1 | 0 = off | P | experimental |
| `xtc_threshold` | same | float 0..0.5 | 0.1 | P | experimental |
| `psv_scale` | same | float >= 0 | 0 = off | P | experimental |
| `psv_seed` | same | u64 | 0 | P | experimental |
| (existing) `fuse_mode` | same | adds value 4 = vote | 0 | P (`P:421-422`) | experimental |
| `dola_layer` | same | int -1..N_LAYERS-2 | -1 = off | P | experimental |
| `dola_alpha` | same | float >= 0 | 1.0 | P | experimental |
| `dola_beta` | same | float (0,1) | 0.1 | P | experimental |
| `regex` | `"regex":"..."` | string <= 4096 bytes, uregex syntax | none | line (T2) | experimental |
| `jump_forward` | same | bool | engine env `BARO_JUMP_FORWARD` | line (T2), hint | experimental |
| `draft` | `"draft":"auto"` | `auto`, `mtp`, `ngram`, `suffix`, `off` | `auto` | line (T2), hint | experimental |
| `think_budget` | same, plus front-computed `"think_end":[ids]`, `"think_close":[ids]`, `"reasoning":bool` | int >= 0 tokens | 0 = off | line (T2) | experimental |
| `think_entropy` | same | float >= 0 nats | 0 = off | line (T2) | experimental |
| `think_entropy_run` | same | int 1..1024 | 24 | line (T2) | experimental |
| `priority` | same | int 0..9, higher first | 5 | line (T2), hint | experimental |
| `lora` | `"lora":[["name",scale],...]` (front accepts `"name"` or `[{"name":..,"scale":..}]`) | <= 4 adapters, scale -4..4 | none | line (T3, spark) | experimental |
| `n` | not forwarded | int 1..8 | 1 | front | experimental |
| `best_of` | not forwarded | int n..8 | = n | front | experimental |
| `sc_n` | not forwarded | 0 or 2..8 | 0 = off | front | experimental |
| `sc_extract` | not forwarded | `last_line`, `last_number`, `boxed`, `regex:<one capture group>` | `last_line` | front | experimental |
| `cascade` | not forwarded | bool | false | front | experimental |
| `cascade_threshold` | not forwarded | float (0,1) | 0.5 | front | experimental |
| `cascade_span` | not forwarded | int 1..64 | 8 | front | experimental |

`think_end` = token ids of `</think>`; `think_close` = token ids of `</think>\n\n`; both from the front's
tokenizer, sent only when a think field is set. `reasoning` already exists (`PR:138`), today sent only
with a schema; T4 sends it whenever a think field is set.

Front validation (T4, one function, HTTP 400 with the field name): ranges above; `regex` with
`response_format`; `sc_n` with `temperature` 0 or absent; `best_of < n`; `n > 1` with `checkpoint`,
`hidden` or `logits_topk`; `cascade` without a cascade engine; `lora` unknown to `/props`.

### 3.2 Which engine implements what

| Key group | engine.mojo dense + MoE | BARO_SEQS path | spark | gemma4 |
|---|---|---|---|---|
| shaping (bias, typical, sigma, dynatemp, DRY, XTC) | T1, m = 1 launch path | refused (T2, `E:1143`) | T3 last step, else refused | refused (T1) |
| PSV, fuse_mode 4 | rows step only (T1) | yes | refused (T3) | refused |
| DoLa | T1 | refused (T2) | refused (T3) | refused |
| regex | T2 | refused (T2, as schema today) | refused (T3) | refused |
| think_* | T2 | refused (T2) | refused (T3) | refused |
| lora | refused (T2) | refused | T3 | refused |
| temperature, top_k, top_p, min_p, seed | exists | exists | exists | T1 adds |

The list of keys to scan for refusals is the first column of 3.1 (rows `logit_bias` to `lora`, without the
three hints). Each engine owner writes its own scan with `json_key` in its own file.

### 3.3 Done-line additions (all additive, absent when unused)

| Key | Meaning | Writer |
|---|---|---|
| `"shape":"bias,dry,sigma,typical,xtc,dyn"` | shaping stages that ran at least once in this request | T1 (W), T3 (SP) |
| `"dola":L` | premature layer used | T1 |
| `"psv":1` | member bias applied | T1 |
| `"draft_src":{"mtp":[d,a],"ngram":[d,a],"suffix":[d,a]}` | drafted and accepted tokens per source | T2 |
| `"gforced":N` | tokens appended by jump-forward | T2 |
| `"think_tokens":N`, `"think_forced":"none"\|"budget"\|"entropy"` | think span length, why it closed | T2 |
| `"preempted":N` | times this request was parked | T2 |
| `"lora":"a+b"` | adapters applied | T3 |
| `"evicted":N`, `"kv_kept":N` | KV rows dropped and kept by the eviction policy | T3 |
| `"yarn":F` (ready line) | effective YaRN factor | T3 |

T4 passes these keys through to `timings` (extend `DoneStats` `PR:204` with one `ext` map filled from
exactly this key list; `stats_json` `M:878` copies it).

### 3.4 Environment knobs (new)

Engine knobs must appear in code as the literal `getenv("BARO_X"`, server knobs as `env::var("BARO_X"`,
or the settings gate cannot see them (`tools/settings-check.mojo:66-84`).

| Knob | Kind | Type, default | Summary | Owner |
|---|---|---|---|---|
| `BARO_NGRAM` (exists, MoE) | env | bool, 0 | Prompt-lookup drafts; now also on dense packs | T2 |
| `BARO_SUFFIX` | env | bool, 0 | Draft from a suffix index of earlier outputs | T2 |
| `BARO_SUFFIX_MIN` | env | int, 4 | Shortest context match that may draft | T2 |
| `BARO_SUFFIX_TOKENS` | env | int, 1000000 | Corpus cap in tokens (newest kept) | T2 |
| `BARO_SUFFIX_FILE` | env | path, unset | Corpus file, loaded at start, appended per request | T2 |
| `BARO_JUMP_FORWARD` | env | bool, 1 | Append grammar-forced tokens without a draw | T2 |
| `BARO_THINK_BUDGET` | env | int, 0 | Think-token cap for requests that send none | T2 |
| `BARO_PREEMPT` | env | bool, 1 | A higher priority request may park a lower one (BARO_SEQS) | T2 |
| `BARO_YARN_FACTOR` | env | float, pack value else 1.0 | YaRN context factor on spark models | T3 |
| `BARO_YARN_ORIG_CTX` | env | int, pack train context | Context the model was trained on | T3 |
| `BARO_KV_EVICT` | env | `off`, `snap`, `recent`, `random`; off | KV eviction policy on spark when the window is full (`random` = reverse arm, bench-only) | T3 |
| `BARO_KV_SINK` | env | int, 4 | First tokens never evicted (attention sinks) | T3 |
| `BARO_KV_EVICT_KEEP` | env | float, 0.5 | Fraction of KV rows kept by one eviction | T3 |
| `BARO_KV_EVICT_WINDOW` | env | int, 32 | Observation steps that score the rows | T3 |
| `BARO_LORA` | env | `name=path,...`, unset | LoRA packs loaded at start (max 4) | T3 |
| `BARO_DISK_CACHE` | server-env | bool, 0 | Save a prefix checkpoint to disk after long chat prompts | T4 |
| `BARO_DISK_CACHE_MIN` | server-env | int, 1024 | Shortest prefix (tokens) worth saving | T4 |
| `BARO_DISK_CACHE_TTL_S` | server-env | int, 604800 | Lifetime of an auto-saved checkpoint | T4 |
| `BARO_DISK_CACHE_EVERY_S` | server-env | int, 60 | Minimum seconds between two auto-saves | T4 |
| `BARO_ENERGY` | server-env | bool, 1 | Sample board power and report J/token in timings | T4 |
| `BARO_POWER_PATH` | server-env | path, auto | hwmon `power1_average` file to read | T4 |
| `BARO_POWER_MS` | server-env | int, 100 | Power sample interval | T4 |
| `BARO_BATCH_DIR` | server-env | path, `$HOME/.cache/baro/batch` | Files and state of /v1/batch jobs | T4 |
| `BARO_BATCH_CONC` | server-env | int, = `--parallel` | Batch requests in flight | T4 |
| `BARO_RERANK_MODEL` | server-env | path, unset | Cross-encoder dir for /v1/rerank; unset = embedding cosine | T4 |
| `BARO_CORS_ORIGINS` | server-env | list, unset | Exact origins allowed to call the API from a browser | T4 |
| `BARO_CASCADE_ENGINE` | server-env | path, unset | Engine binary of the big model | T4 |
| `BARO_CASCADE_PACK` | server-env | path, unset | Pack of the big model | T4 |
| `BARO_MAX_N` | server-env | int, 8 | Upper bound of `n`, `best_of`, `sc_n` | T4 |

Every row of 3.1 and 3.4 gets a `[[setting]]` in `docs/settings.toml` and every env row a table in
`docs/settings-template.toml` (T5), in the shape of the existing entries (`docs/settings.toml:1-13` header,
`:1220-1232` example): `key`, `group`, `label`, `type`, `kind`, `default`, `min`/`max`, `restart`
(false for request fields, true for env), `level` (advanced), `status` (experimental), `models`,
`sources`, `summary` (the column above, one sentence), `help` (what it does, cost, source lines; a claim
with no receipt says "unmeasured").

## 4. Items

### Item 1 and 2: logit shaping (T1; spark hook T3)

Order of stages for one generated token (m = 1, past the prompt):

```
penalties (exists, W:2412-2460) -> logit_bias -> DRY -> top_n_sigma -> typical_p -> XTC -> dynatemp
  -> [grammar mask + top_k -> top_p -> min_p -> draw: the existing sampler, W:2478-2500]
```

llama.cpp runs typical_p and XTC between top_k and top_p; here they run before the fused sampler. This
difference is stated in the settings help. A removed token is written as the sampler's invalid value
(read `kernels/sample.mojo:91` `is_valid`; do not guess the constant).

New files:
- `kernels/logit_shape.mojo`
  - `amar_logit_add[XLayout, ILayout, VLayout](X, Ids: i32[CAP], Vals: f32[CAP], Npair: i32[1], n: Int32, ban: Float32)`:
    `X[id] += val`; `val <= ban` (ban = -100) writes the invalid value. One launch serves logit_bias and
    DRY (host merges both lists, CAP = `SAMP_CAP`). Pattern: `amar_apply_penalties`, `kernels/sample.mojo:1097`.
  - `amar_logit_shape[XLayout, SLayout](X, S: f32[8], n, top_n_sigma, typical_p, xtc_probability, xtc_threshold, dyn_range, dyn_exponent, temperature, seed, counter)`:
    one workgroup of `SAMP_THREADS` per row. (1) max, mean, sigma over valid entries; remove
    `x < max - top_n_sigma * sigma`. (2) logZ and entropy H at T = 1. (3) typical: keep the smallest set,
    ordered by `|(-log p) - H|` ascending, ties by lower id, whose mass reaches `typical_p`. The set must
    equal the host oracle exactly; use the exact-cut machinery (`refine` `sample.mojo:296`, `sample_cut`
    `:639`) as precedent, not a coarse histogram. (4) XTC: one uniform from Philox stream 7
    (`rng_word`, `sample.mojo:55`, row 0, counter = position); if `u < xtc_probability` and at least two
    valid tokens have `p >= xtc_threshold`, remove all of them except the least probable. (5) dynatemp:
    `Tmin = max(0, T - range)`, `Tmax = T + range`, `Td = Tmin + (Tmax - Tmin) * (H2 / log(nvalid))^exponent`
    with H2 the entropy after stages 1 to 4; scale the row by `T / Td` so the unchanged sampler at T draws
    at Td. Off at T <= 0. `S = [max, logZ, H, sigma, nvalid, Td, xtc_fired, 0]`.
- `serve/samplers.mojo` (host): `shape_active(sample) -> Bool`; `dry_pairs(history, tok_bytes lookup, sample, mut ids, mut vals)`
  (longest repeated suffix per candidate with the Z algorithm over the last `dry_penalty_last_n` tokens,
  restart at a breaker token; penalty `multiplier * base^(len - allowed_length)` for `len >= allowed_length`);
  breaker test on token bytes from the grammar vocab (`mm.vocab[].token_bytes`, used at `W:2534`),
  loaded lazily with `GrammarRuntime(packdir)` (`serve/grammar_rt.mojo:24`).
- `serve/sample_ref.mojo`: host oracle for every stage (`typical_mask`, `nsigma_mask`, `xtc_mask`,
  `dyn_temp`, `dry_pairs_ref` written independently of `samplers.mojo`: brute force O(n^2)).
- `kernels/test_logit_shape.mojo`: device against oracle on real logits rows (fixture pattern of
  `kernels/test_sample_pen.mojo:50`): masks equal as sets, adds bit-equal, `Td` within 1 ulp-scaled
  tolerance stated in the test, one known-bad case per checker.

Hooks (T1, `W`): `plain_head` (`W:1605`) gets `and not shape_active(cfg.sample)`; the stage launches go
between the penalties block and `grammar_here` (`W:2468-2478`), same scope rule as penalties
(`m == 1 and st.pos + 1 >= cfg.n_prompt`); the history copy at `W:2416-2422` is reused (DRY needs the
prompt tail too: keep a host mirror, never a per-token full copy). `P`: new members in `SampleParams`
(`P:167`), defaults in `default_sample_params` (`P:204`, the only constructor: `grep 'SampleParams('`
finds no other), parsing before the final `return ""` (`P:426`), `fuse_mode` bound 4 at `P:421-422`. Speculation: T2 turns spec
off for a shaped request (4, T2 hooks); T1's own checks send `"spec":false`.

Spark (T3, last step): the same two kernels before `k_sample` / `k_sample_masked` (`SP:1739-1762`); lift
nothing else. If `kernels/logit_shape.mojo` is not committed when T3 gets there, spark refuses the keys
and the hook goes to the integrator.

Checks: `kernels/test_logit_shape` PASS; engine check `bench/feat/sample/check.sh` (real request lines to
a lane-built engine): per stage one control and one armed request on 20 prompts, verdict
`PASS stage=S changed=k/20 shape=<done word>`, `changed >= 1` required, and the all-off arm equals the
base binary (rule 5). wavewait capture of both kernels. No perf claim; cost per token is reported
(ms/token armed against control, same job).

### Item 9: logit PSV (T1)

Member request of a fuse group sends `psv_scale` s and `psv_seed` k. Before `amar_fuse_stats`
(`serve/rows.mojo:203`), each member row gets `x[i] += s * z(k, i)`, z = standard normal from Philox
keyed by (k, token id i), independent of the position (the bias is FIXED for the member). `fuse_mode 4`
(vote): every member's argmax after bias gets one vote; winner = most votes, tie = larger summed
log-prob (`S[3j]` normaliser, `kernels/fuse.mojo:47`). Kernel work in `kernels/fuse.mojo`
(`amar_fuse_bias` new, mode 4 in `amar_fuse_rows` `:52`). "Pick biases on validation" =
`bench/feat/sample/psv-select.sh`: S seeds on dev items, writes the chosen seeds; held-out items judge.
Checks: `kernels/test_fuse_psv.mojo` against a host oracle; `psv_scale 0` byte-identical logits;
`bench/check-fuse-mutants.sh` extended; wavewait capture. Quality: prereg, reported as measured, no bar.

### Item 10: DoLa (T1, engine.mojo launch path)

`dola_layer` L: after block L the residual row is copied device-to-device to scratch (capture staging
precedent, `W:2251`); after the normal head, the final-norm + head GEMV runs once more on the scratch row
into logits row 1; `amar_fuse_rows` mode 3 (`kernels/fuse.mojo:81-83,93-96`) with rows (0, 1),
`alpha = dola_alpha`, `beta = dola_beta` writes `logp_final - alpha * logp_early` with the plausibility
cut into row 0; the sampler runs as usual. `use_mega` (`W:1606`) gets `and cfg.sample.dola_layer < 0`.
Static layer only (the paper's per-token layer choice by JSD is a follow-up). Cost: one extra head GEMV
per token, measured and stated. Checks: early logits row equals a host oracle on the dumped layer row
(`BARO_DUMP` slot 2L+1, `E:1815-1818`) within the GEMV oracle floor stated in the test; `dola_layer -1`
identical (rule 5); armed run changes >= 1 of 20 outputs; done word `dola`.

### Item 29: Gemma-4-E2B serve with sampling (T1)

`serve/gemma4.mojo` gets the sampler the way spark has it (`SP:222-223,1739-1762`): `amar_sample_row`
at temperature > 0, argmax pair untouched at 0; `seed`, `top_k`, `top_p`, `min_p`; refusal of the keys of
3.2. Served with `baro-serve --engine .work/feat/sample/gemma4-engine --pack <pack>` (no `tools/baro`
edit: lane easy owns it); `profiles/gemma4-e2b.toml`; build line from the file's docstring (line 14).
Checks: existing gates still pass (`bench/gemma4-tok-parity.sh`, `bench/gemma4-layers.sh`,
`bench/gemma4-chat.sh`); new `bench/gemma4-serve.sh`: real HTTP chat request, T = 0 ids equal the
one-shot `BARO_GEN` path, same seed twice = same ids, two seeds differ. Gemma 3, Mistral, Phi-4: not on
disk, reported as skipped.

### Item 3 and 12: prompt-lookup and suffix drafts on dense (T2)

Dense already verifies externally supplied drafts: DFlash2 writes draft ids to `toks_d` and calls
`step_window(..., ngram_n)` (`E:2853-2870`; window `W:1537-1541`). T2 routes n-gram and suffix proposals
through the same call for `not IS_MOE`, and keeps the MoE path.

- Source choice per step (`draft` field, env defaults): `suffix` if `BARO_SUFFIX=1` and the match is
  >= `BARO_SUFFIX_MIN`; else `ngram` if `BARO_NGRAM=1` and it proposes >= `BARO_NGRAM_MIN` (`E:1848`);
  else MTP when the pack has a draft head. `spec_env` (`E:1926`) becomes true for dense with
  `BARO_NGRAM=1` or `BARO_SUFFIX=1`.
- Compose with MTP needs W-3 (T1, first commit, exact edit): `W:1542`
  `if cfg.spec and MEGA_ALLOWED and not (st.pos + 1 < cfg.n_prompt):` becomes
  `if cfg.spec and MEGA_ALLOWED and ngram_n == 0 and not (st.pos + 1 < cfg.n_prompt):`. Inert today (no
  dense caller passes `ngram_n > 0` with `cfg.spec` true: DFlash2 runs with `BARO_SPEC=dflash2`,
  `E:1897`). Until W-3 is in HEAD, T2 measures the choose mode (`BARO_SPEC=0 BARO_NGRAM=1`).
- kq packs have no MTP path (`E:2495-2499`): n-gram and suffix are their only drafts; check first that
  the kq trunk runs an m > 1 verify window, else report it as the limiter.
- `serve/suffix.mojo`: `struct SuffixIndex` = online suffix automaton over the id stream of finished
  outputs (separator id -1 between documents). `extend(ids)`, `propose(context, limit, min_len) -> (ids, match_len)`:
  longest suffix of the last 32 context tokens present in the corpus, continuation of its most recent
  occurrence, length `min(limit, match_len)`. Cap `BARO_SUFFIX_TOKENS` (rebuild from the newest half when
  full). File `BARO_SUFFIX_FILE`, format BSUF01: 8-byte magic, u64 count, then little-endian i32 ids
  (append at request end, load at start). `serve/test_suffix.mojo`: against a brute-force matcher,
  including the full-corpus rebuild.
- Stop sequences: the n-gram path cuts a draft at a stop id (`E:2843-2846`) and turns drafts off for
  multi-id stops (`E:2775-2779`); keep both for the new sources.

Gates: identity = teacher-forced agreement of the verify-window path against the m = 1 path with a
same-arm control, as the DFlash2 forced mode (`E:2859-2870`); bar in the prereg before the run. Perf:
`bench/feat/loop/prereg.md` frozen by commit, then 20-prompt median, arms on the q4 pack {MTP k=2,
ngram, ngram+MTP, suffix warm, suffix cold}, on the kq pack {no draft, ngram, suffix}; done line
`draft_src` is the read-back. "Compose or choose" is decided by that table; the default stays as today
unless an arm is faster and keeps identity.

### Item 4: jump-forward (T2)

- `grammar/matcher.mojo`: `def forced(mut self, mut out: List[Int], cap: Int) -> Int`: while the matcher
  is not terminated and `fill_mask` leaves exactly one legal token (`Bitset.count`,
  `grammar/automaton.mojo:26`), `accept` it and append; stops at `cap` (MROWS - 1). Unit test
  `grammar/test_forced.mojo`: on fixed schemas the forced run equals the tokens a masked greedy decode
  takes at those positions (replayed with `snapshot` / `rollback`, `matcher.mojo:42,46`).
- Engine (single-sequence loop only; the multi-sequence path refuses schemas, `E:1143`): after a
  grammar-governed token, ask `forced`; write the ids to `toks_d` after the current position; treat them
  as known rows: they run through the prompt-replay branch (`W:1531-1533`, m up to `replay_m`) with no
  draw. T2 owns the accounting in `E`: one `tok` line per forced id, counted in `n`, stop sequences
  checked, `grammar_accepted` and `grammar_masked_draws` stay equal (`W:1043-1049`), penalties history
  stays correct, done word `gforced`. Off when `jump_forward` false or `BARO_JUMP_FORWARD=0`.
- Forced rows are computed by the replay kernels, not the m = 1 decode kernels, so later tokens are not
  bit-guaranteed. Gate: same engine process, per-request arms `jump_forward` true/false, 20 schema
  prompts at T = 0: report id equality; the verdict is teacher-forced agreement with the same-arm
  control and a bar set before the run. Perf: prereg, tokens/s on the same 20, plus the grammar compile
  time (26 s per request is on record, `profiles/ornith9b-batch-json.toml`), reported, not fixed here.

### Item 5: regex constraint (T2 engine, T4 front)

Engine: next to the schema block (`E:2515-2537`): `parse_str_field(line, "regex")`; compile through the
regex-to-matcher path that tool names use (`compile_tool_matcher`, `serve/grammar_rt.mojo:52`; read its
release flag first, a full-reply matcher must STOP at termination like a schema, not release like a tool
name, `E:1284-1296`); `wst.grammar` set, `spec = False`, `grammar_pending_think` from `reasoning`.
Schema and regex together: error line. Front: `regex` (alias `guided_regex`), 400 with
`response_format`. Check: `bench/feat/loop/check.sh` sends 10 patterns; every reply fully matches under
an independent matcher (`python3 -c` with `re.fullmatch` as oracle, inline, no new file under `tools/`);
one impossible pattern returns the named error; done word `grammar` is `done`.

### Item 8: thinking budget (T2 engine, T4 front)

Engine works on ids only. In think = `reasoning` true and `think_end` not yet seen in the generated
tail. Budget: when think tokens >= `think_budget`, append `think_close` as known rows (the item 4
mechanism) and continue. Entropy rule: after each m = 1 step, `amar_fuse_stats`
(`kernels/fuse.mojo:16`, `S[2]` = entropy) on logits row 0 and one f32 read-back; `think_entropy_run`
consecutive values under `think_entropy` close the span the same way. The entropy rule needs the head
unfolded and m = 1: it sets the `want_extra` input of `decide_path` (`E:2789`, `serve/wire.mojo:202`)
and turns spec off; the plain budget keeps spec (overshoot <= draft width, stated). Done words
`think_tokens`, `think_forced`. Checks: budget below the natural think length: `think_tokens <= budget + k`
and the reply continues after the close; budget above it: ids identical to the no-budget request (same
process); entropy rule: fires on a prompt chosen before the run, and a threshold of 0 never fires.

### Item 21: priority and preemption (T2)

`priority` 0..9 (5 default). Single-sequence loop: pending lines are admitted by priority, FIFO within.
`serve_seqs` (`E:1497`): the admission loop (`E:1542-1584`) walks `pending` in priority order. Preempt
(`BARO_PREEMPT=1`): all slots busy and a pending request outranks the lowest active one: the victim (lowest
priority, then youngest; never one with an active grammar matcher or a fuse group) takes a chain
checkpoint at its position (`pair_after_step` save path, `E:1210`; `serve/prefix.mojo:199-231`), leaves
its slot, and is re-queued inside the engine as a continuation (prompt + generated ids, remaining n, same
id, stop tail kept). On re-admission `chain.lookup` (`E:1151`) restores it. The sampler is counter-based
(counter = position, `rows.mojo:382`), so a parked request draws the same tokens. Gate (identity, exact):
ids of a low-priority request with and without a preempting burst are equal, at T = 0 and at T = 0.8
seeded; `preempted >= 1` in its done line; the high-priority TTFT with preemption is lower than without
(measured, same job). KV pool: a parked request keeps its pages; refuse to park when
`chain.free_pages()` cannot hold the newcomer (then it waits, as today `E:1157-1160`).

### T2 hooks that serve other items

In `E`, with the key list of 3.2: (a) `spec = False` for a request with any shaping key, `dola_layer`,
`think_entropy` or `regex` (pattern `E:2519`); (b) refusal of `lora`; (c) in `pair_admit` (`E:1143`)
refusal of shaping keys, `dola_layer`, `regex`, `think_*`. All by `json_key` on the raw line in
`serve/feat_loop.mojo` (new, T2).

### Item 15: YaRN in spark (T3)

Factor s from the pack profile (GGUF `rope.scaling.factor` when type is yarn; `tools/model-id.py:212-214`
accepts only none or yarn x4 today and must accept any factor for the spark family) or
`BARO_YARN_FACTOR`; 1.0 = today's code path, byte-identical. Formula: llama.cpp `rope_yarn` as the repo
already implements it (`cpu/ops.mojo:77`, device `kernels/attn.mojo:380`, constants
`serve/model_qwen35.mojo:17-24`): per rotation pair a blend of the scaled and unscaled angle by the ramp
between `YARN_LOW` and `YARN_HIGH`, and the magnitude factor `mscale = 1 + 0.1 ln(s)`. Spark route: the
per-pair frequency table hook (`rope_ff`, `SP:442`, kernels with `FF=ROPE_FREQS`, `SP:190-206`) carries
the per-pair factor, built on the host at load; `mscale` multiplies q and k rows. Every rope call site
gets it: decode (`SP:1600-1609`), batched prefill (`SP:495-517`), micro-sequences (`SP:556-569`). Ready
line word `yarn`. Gate: s = 1 identical (rule 5 on the spark refs); s > 1: teacher-forced agreement
against llama.cpp run with the same factor and original context, with a llama-to-llama control first;
bar in `bench/feat/spark/prereg.md`.

### Item 16: attention sinks + SnapKV eviction on spark (T3)

Goal: generation past the KV window without a re-prefill. `BARO_KV_EVICT=snap`.
- Split position from slot: rope uses the true position, KV append and attention length use the slot
  count. Today both are `pos` (`SP:1559`, `SP:1600-1609`); K is rotated at append, so kept rows stay
  valid after compaction.
- Score: in the last `BARO_KV_EVICT_WINDOW` steps before the trigger (slots >= TMAX - 256), a scoring
  kernel `amar_attn_score` (new, `kernels/spark_feat.mojo`) adds each query's attention weights per slot
  into `score_d[T]` (max over heads, sum over layers and steps). Decode attention kernels are not edited.
- Select: keep the first `BARO_KV_SINK` slots, the last quarter of the budget (recent), and the top
  scores after a max-pool of width 7, until `BARO_KV_EVICT_KEEP * TMAX` rows. `recent` policy = sinks +
  newest rows; `random` = sinks + random rows (reverse arm).
- Compact: `amar_kv_compact` gathers K and V rows of every layer and head through the ascending keep
  list into scratch and back (no in-place parallel overlap); `toks` compacted the same way.
- Host logic `serve/kv_evict.mojo`. Done words `evicted`, `kv_kept`.
Gate: policy off = identical; policy on but never triggered = identical; triggered: teacher-forced
agreement of the continuation against the same model with a window that needs no eviction (control =
that big-window run twice), arms `snap`, `recent`, `random`; bars and the expected order
(snap >= recent > random) frozen before the run; an arm that beats its expected better is reported, not
hidden. Kernel tests on real KV bytes against a host gather and a host attention sum.

### Item 22: multi-LoRA hot swap (T3, spark engine)

- Pack BLOR01 (`tools/lora-pack.mojo` from a GGUF LoRA adapter, tensors `<base>.lora_a` [r, in] and
  `<base>.lora_b` [out, r]; `tools/lora-synth.mojo` writes a seeded random adapter for tests): header
  magic `BLOR01`, u32 n_targets, u32 rank, f32 alpha, then per target: u16 layer, u16 kind
  (0 q, 1 k, 2 v, 3 o, 4 up, 5 down, 6 gate), u32 in, u32 out, offsets; f32 data. Scale applied =
  `request scale * alpha / rank`.
- `BARO_LORA=name=path,...` loads up to 4 packs into VRAM at start (bytes printed, counted in the
  pack-fit budget). Request `lora` picks adapters by name: a pointer switch, no reload.
- Side path: after the base GEMV of a targeted weight, `amar_lora_apply` (new): `y += scale * B (A x)`,
  rank <= 64, t = A x in LDS. A LoRA request runs token-by-token prefill (per-request off switch as the
  semantic path, `SP:1532`); the cost is stated. `/props` lists the loaded names (T4 reads the ready
  line word `"lora":[names]`).
Checks: kernel byte test against a host f64 reference rounded to f32 on real rows; scale 0 and B = 0
identical to the base; a random adapter at scale 1 lowers forced agreement (must change); two requests
with different adapters back to back equal their single runs (hot swap). Converter against llama.cpp
`--lora` only if a GGUF LoRA for an on-disk spark model exists (`~/Models/library/nonet-lora`: check its
base); else the converter is UNVERIFIED and said so.

### Item 6 and 7: n, best_of, self-consistency (T4, `serve/src/multi.rs`)

`n` requests fan out as `best_of` (default n) engine requests with seeds `seed + i` (random base when
absent), same ckpt hints. On a `--parallel` engine they decode in one rows step and share prefix pages;
on a single-sequence engine they queue. Response: `choices[0..n)`, `usage` summed, per-choice `timings`.
Streaming: chunks carry `index`. `best_of > n`: rank by mean token logprob (internal `top_logprobs: 1`);
the multi-sequence path refuses logprobs (`E:1143`), so on a `--parallel` engine `best_of > n` answers
400 `best_of_needs_single_session`. Follow-up (not in this lane): chosen-token logprob on the rows step.
Self-consistency: `sc_n` rows at the request temperature; answer = `sc_extract` applied to the content
after the think split (`M:1713`); majority vote (tie: earliest); the reply is the first row with the
winning answer, plus `baro.self_consistency = {n, winner, agreement, votes:[{answer,count}], answers:[..]}`;
with `stream` the winner is sent as one delta at the end. Temperature 0: 400.

### Item 11: token cascade (T4, `serve/src/cascade.rs`, last in T4's order)

Second engine from `BARO_CASCADE_ENGINE` + `BARO_CASCADE_PACK` (or `--cascade-engine`, `--cascade-pack`),
spawned with `Engine::spawn` (`serve/src/engine.rs:154`). Boot refuses the pair unless both packs carry
the same tokenizer sha256 (`Identity`, `checkpoints.rs:159-244`). Loop for `cascade: true`:
1. small engine: prompt T, `top_logprobs: 1`, stream; accept tokens while `p >= cascade_threshold`;
2. on the first token below it: cancel the small request (`{"cancel":id}`), drop that token; big engine:
   prompt T + accepted, `n = cascade_span`; append its tokens;
3. back to 1 with the longer prompt, until stop or `max_tokens`.
Each engine restores its own prefix chain on the next submit; spark has no chain (`serve/PROTOCOL.md:13-16`;
read its `kv_keep` prefix reuse at `SP:1530` first), so a spark pair may pay a batched re-prefill per
switch: measured and stated. `timings.cascade =
{small_tokens, big_tokens, switches}`. Candidate pairs on disk (same family, both fit beside the desktop):
Qwen3-1.7B (`~/Models/qwen3-1.7b-gguf`) with Qwen3-8B; Llama-3.2-1B with Llama-3.1-8B. Pick by tokenizer
sha and `pack-fit`. Checks: protocol test with two stub engines (labelled stub, P31); real pair: threshold 0
gives the small model's ids, threshold 1 gives the big model's ids (two exact identities), a mid threshold
reports the token split and tok/s. No quality claim without a prereg.

### Item 13: disk prefix cache (T4, `serve/src/diskcache.rs` + `checkpoints.rs`)

Reuse the registry (file = BAROST01 state + JSON sidecar, id = hash of the tokens, `checkpoints.rs:394-409`).
With `BARO_DISK_CACHE=1`: default dir `$HOME/.cache/baro/prefix/<first 16 hex of the pack identity>/`
when `BARO_CKPT_DIR` is unset; default disk cap 20 GiB when `BARO_CKPT_DISK_BYTES` is unset. After a
chat request whose prompt has >= `BARO_DISK_CACHE_MIN` tokens and whose last role boundary
(`role_boundaries`, `M:2151`) is not covered by a registry entry, a background task saves that prefix
with `create_from_tokens` (`checkpoints.rs:612`), TTL `BARO_DISK_CACHE_TTL_S`, at most one save per
`BARO_DISK_CACHE_EVERY_S`; an older entry that is a strict prefix of the new one and was auto-created is
removed. Restore is the existing auto path (`M:2194-2203`). Readers of the dir: any baro-serve on this
box; the identity check stays (`M:2195`). Check: request, stop the server, start it, same conversation
plus one turn: `state_source` `auto`, `usage.baro.cached_tokens > 0`, TTFT lower than the cold run
(numbers in the report); a different pack ignores the file.

### Item 14: cache_control and cached tokens (T5 Mojo front, T4 Rust usage)

Mojo front (`serve/front/anthropic.mojo:153` `parse_messages`): `cache_control: {"type":"ephemeral"}` on
`system` blocks, `tools`, and message content blocks (max 4 breakpoints). Token position of a
breakpoint = common-prefix length of the full prompt ids and the ids of the render cut after that block;
the positions go out as `ckpt` hints (the field exists, `serve/front/api.mojo:46`, unused). Usage
(`anthropic.mojo:264-276`, stream start `:408-420`): `cache_read_input_tokens` = engine `cached`;
`cache_creation_input_tokens` = `max(0, last breakpoint - cached)` when a breakpoint exists;
`input_tokens` = prompt tokens minus both. OpenAI shape on both fronts:
`usage.prompt_tokens_details.cached_tokens` beside the existing `usage.baro` (`M:910-914` T4,
`api.mojo:751` T5). Checks: `serve/front/test_anthropic.mojo` cases (oracle rows in
`serve/front/testdata/`); real `/v1/messages` twice against baro-front with a real engine: second call
`cache_read_input_tokens > 0` and equal to the engine's `cached`.

### Item 18: J/token (T4, `serve/src/energy.rs`)

Method = the repo standard (`bench/energy-run.sh`): hwmon `power1_average` (microwatt) of the amdgpu
card with the largest `mem_info_vram_total`, every `BARO_POWER_MS`; RAPL `energy_uj` delta (wrap at
`max_energy_range_uj`). The sampler runs only while a request is in flight. Per request, over
[submit, done]: `timings.energy_j` (board power integral divided by the number of requests in flight at
each sample), `timings.j_per_token` = energy_j / completion tokens, `timings.watts_avg`,
`timings.cpu_energy_j` (package, not divided, labelled whole-package), `timings.energy_src`
(`amdgpu-hwmon` or `none`), `timings.energy_shared` (max requests in flight). Board power includes other
GPU jobs: the help text says so. Unreadable sensor: the fields are absent and `energy_src` is `none`
(never a zero). Check: one 2K-prompt request; `j_per_token` within 10% of `watts * decode wall / n` from
a 100 ms shell sampler started by the check around the same request.

### Item 20: /v1/batch (T4, `serve/src/batch.rs`)

OpenAI Batch subset, files under `BARO_BATCH_DIR`:
`POST /v1/files` (multipart, `purpose=batch`) -> `{id:"file-<16hex>",bytes,filename}`;
`GET /v1/files/{id}/content`; `POST /v1/batches` `{input_file_id, endpoint, completion_window}` -> batch
object (`id`, `status` validating | in_progress | completed | failed | cancelled, `request_counts`,
`output_file_id`, `error_file_id`); `GET /v1/batches/{id}`; `GET /v1/batches`;
`POST /v1/batches/{id}/cancel`; and `POST /v1/batch` with a raw JSONL body = upload + create in one call.
Input line: `{"custom_id","method":"POST","url":"/v1/chat/completions"|"/v1/completions","body":{..}}`.
Output line: `{"id","custom_id","response":{"status_code","body"},"error"}`. Runner: one task per batch,
`BARO_BATCH_CONC` in flight, longest prompt first, each body runs the normal non-stream path with
`priority: 0` (interactive requests outrank it, item 21). State `<dir>/<batch>.json`; a restart resumes
an in_progress batch from the output lines already written (by `custom_id`). Safety: ids are generated
hex, never client paths; file size cap 200 MB; `url` restricted to the two endpoints. Check: 40-line
JSONL on a `--parallel 8` engine: 40 output lines, every `custom_id` once, a bad line in the error file,
kill and restart mid-run completes without duplicates.

### Item 23: /v1/rerank (T4, `serve/src/rerank.rs`)

`POST /v1/rerank` and `/rerank`: `{model?, query, documents:[string|{text}], top_n?, return_documents?}`
-> `{model, results:[{index, relevance_score, document?}], usage:{total_tokens}}`, sorted descending.
Default scorer: the embed sidecar (`embed.rs:147`), cosine mapped to [0,1], `model` =
`bge-small-en-v1.5`. `BARO_RERANK_MODEL` (cross-encoder, `~/Models/ms-marco-MiniLM-L-6-v2` is on disk):
only if `embed/bge.mojo` can load it and a classifier head is added there; else reported as not built.
Limits: 256 documents, each cut to `BARO_EMBED_MAX_TOKENS`. Check: real request with 6 documents, the
planted relevant one ranks first; `top_n`; 503 with the build hint when the sidecar is missing
(`embed.rs:124`).

### CORS (T4, `serve/src/cors.rs`), needed by item 26

No CORS exists today (`grep -i cors serve/src` empty). Opt-in allowlist only: `BARO_CORS_ORIGINS` /
`--cors-origin` exact origins; a listed origin gets `Access-Control-Allow-Origin: <that origin>`,
`Allow-Headers: content-type, authorization`, `Allow-Methods: GET, POST, DELETE, OPTIONS`, and OPTIONS
answers 204. Never `*`: a wildcard lets any web page in the user's browser drive the local model.

### Items 25 to 28: GUI (T5 new files, T4 wiring)

New files only, under `serve/web/feat/`: `boot.js` (module entry, builds its own DOM: a "Lab" button in
the header and a panel; settings in `localStorage` key `baro.feat.v1`), `heatmap.js`, `compare.js`,
`steer.js`, `confidence.js`, `feat.css`. Style: the app's tokens (`serve/web/app.css`), dark.

Contract with `app.js` (T4 adds exactly this, about 12 lines):
- before the fetch at `app.js:281`: `document.dispatchEvent(new CustomEvent("baro:request", {detail: {body}}))`
  where `body` is the request object (listeners may add fields);
- per parsed SSE object (`app.js:336`): `baro:chunk` with `{obj, bubble: assistantBubble}`;
- at the end of the stream: `baro:done` with `{bubble, text, timings, usage}`;
- `window.baroApp = { get settings() { return settings; }, send: sendMessage };`
`index.html` (T4): `<link rel="stylesheet" href="/web/feat/feat.css">` in head and
`<script type="module" src="/web/feat/boot.js"></script>` after `app.js` (`index.html:125`).
`serve/src/web.rs` (T4): six `Asset` rows with `include_bytes!` (table at `web.rs:18`). `sw.js` (T4):
the six paths in `SHELL` (`sw.js:4-11`) and a new `CACHE` name (`sw.js:3`; xfuse also renames it: at
merge take a fresh name).

- 25 heatmap: on `baro:request` adds `logprobs: true, top_logprobs: 5`; per token span coloured by the
  chosen token's probability; hover shows the top-5 alternatives and the entropy estimate over top-5 plus
  the remainder mass (data: `choices[0].logprobs`, `M:1068,2256`). The panel says the cost: logprobs take
  the request off the folded head (`W:1605`).
- 26 compare: two server addresses (A = `settings.serverUrl`, B = a second field), the same messages to
  both, two columns, per column TTFT, tok/s, `j_per_token`; B needs `BARO_CORS_ORIGINS` on its server
  (the panel shows that line when the fetch fails).
- 27 steering presets: sliders for `scale` and `layer`, fields `bank`, `row`; presets in localStorage,
  import/export JSON; on `baro:request` adds `steer: {bank, layer, row, scale}` (`ChatReq.steer`, struct
  at `M:1413`; engine needs `BARO_STEER_SERVE=1`, `E:1887`); the server's error text is shown as is.
- 28 confidence badge: per reply, geometric-mean token probability of the content (think excluded),
  lowest token, count under 0.5; green >= 0.85, amber >= 0.6, red below; with self-consistency it shows
  `agreement`. Adds `logprobs: true, top_logprobs: 1` when on.

T5 looks at the result in a browser on a snapshot build: detached worktree (rule 3), its feat files plus
the wiring lines above applied locally, `cargo build` there, real engine, `amarbaro-devtools`. T4
commits the same wiring; the integrator repeats the look on the lane tree.

## 5. File ownership (disjoint)

| Task | Owns |
|---|---|
| T1 sample | `serve/serve_proto.mojo`, `serve/test_serve_proto.mojo`, `serve/window.mojo`, `serve/rows.mojo`, `serve/sample_ref.mojo`, `serve/samplers.mojo` (new), `serve/gemma4.mojo`, `kernels/sample.mojo`, `kernels/fuse.mojo`, `kernels/logit_shape.mojo` (new), `kernels/test_logit_shape.mojo` (new), `kernels/test_fuse_psv.mojo` (new), `kernels/test_sample_ref.mojo`, `bench/check-fuse-mutants.sh`, `bench/gemma4-serve.sh` (new), `profiles/gemma4-e2b.toml` (new), `bench/feat/sample/**`, `bench/ww-golden/amar_logit_*`, `bench/ww-golden/amar_fuse_*`, `exchange/receipts/features/sample/**`, its report |
| T2 loop | `serve/engine.mojo`, `serve/wire.mojo`, `serve/prefix.mojo`, `serve/ngram.mojo`, `serve/test_ngram.mojo`, `serve/suffix.mojo` (new), `serve/test_suffix.mojo` (new), `serve/feat_loop.mojo` (new), `serve/test_feat_loop.mojo` (new), `serve/grammar_rt.mojo`, `grammar/matcher.mojo`, `grammar/test_forced.mojo` (new), `bench/feat/loop/**`, `exchange/receipts/features/loop/**`, its report |
| T3 spark | `serve/spark.mojo`, `serve/lora.mojo` (new), `serve/kv_evict.mojo` (new), `kernels/spark_kernels.mojo`, `kernels/slens_kernels.mojo`, `kernels/spark_feat.mojo` (new), `kernels/test_spark_feat.mojo` (new), `tools/lora-pack.mojo` (new), `tools/lora-synth.mojo` (new), `tools/model-id.py`, `bench/feat/spark/**`, `bench/ww-golden/amar_lora_*`, `bench/ww-golden/amar_kv_*`, `bench/ww-golden/amar_attn_score*`, `exchange/receipts/features/spark/**`, its report |
| T4 front | `serve/src/main.rs`, `serve/src/protocol.rs`, `serve/src/engine.rs`, `serve/src/checkpoints.rs`, `serve/src/turn.rs`, `serve/src/embed.rs`, `serve/src/embeddings.rs`, `serve/src/web.rs`, `serve/src/bin/**`, new `serve/src/{feat,multi,cascade,diskcache,energy,batch,rerank,cors}.rs`, `serve/Cargo.toml`, `serve/Cargo.lock`, `serve/PROTOCOL.md`, `serve/web/index.html`, `serve/web/app.js`, `serve/web/sw.js`, `embed/**`, `bench/feat/front/**`, `exchange/receipts/features/front/**`, its report |
| T5 gui-docs | `serve/web/feat/**` (new), `serve/front/anthropic.mojo`, `serve/front/api.mojo`, `serve/front/test_anthropic.mojo`, `serve/front/test_http.mojo`, `serve/front/testdata/**`, `docs/settings.toml`, `docs/settings-template.toml`, `docs/KERNELS.md` (generated), `README.md` (generated settings table only), `docs/CAPABILITIES.md`, `docs/features.md` (new), `skills/mojo-baro-operate/**`, `run-tests.sh`, `bench/feat/gui/**`, `exchange/receipts/features/gui/**`, its report |

Nobody edits: `kernels/matmul*.mojo`, `kernels/elementwise.mojo`, `kernels/attn.mojo`, `tools/baro`,
`serve/src/text.rs`, `serve/harness.mojo`, `serve/registry.mojo`, `serve/web/app.css`, `docs/rules.md`,
`tools/ci-checks.sh`, this file.

Cross-task dependencies (the only ones):

| Needs | From | What | If late |
|---|---|---|---|
| T2 compose mode | T1 | W-3, one line at `W:1542`, T1's FIRST commit | T2 measures choose mode, reports compose UNVERIFIED |
| T3 spark shaping | T1 | `kernels/logit_shape.mojo`, `serve/samplers.mojo`, `SampleParams` members | spark refuses the keys, hook to the integrator |
| HTTP use of engine fields | T4 forwards, T1/T2/T3 implement | wire table 3.1 | each side checks at its own boundary (engine: request lines; front: request-line unit test `M:2818` pattern + stub engine) |
| GUI in the real app | T4 | wiring lines of items 25 to 28 | T5 checks on a snapshot build |
| settings gate green | all | literal `getenv("BARO_X"` / `env::var("BARO_X"` and `SamplerFields` members exactly as 3.1 and 3.4 | integrator prunes entries of knobs that did not land |

## 6. Readers of the state this lane changes

| State | Readers | Kept safe by |
|---|---|---|
| request line | engine.mojo, spark.mojo, gemma4.mojo, q4x.mojo, cpu/engine_cpu.mojo, stub engines, bench harnesses that call `parse_request` (`grep -l default_sample_params`: 13 files) | new keys absent = identical line; `parse_request` signature unchanged; `SampleParams` grows only through `default_sample_params` |
| done line / `timings` | baro-serve, baro-front (`serve/front/api.mojo:709`), router, bench scripts, phone app, amarbaro-cua clients | additive keys only |
| `/v1/chat/completions` body | PWA `serve/web/app.js`, ModelLauncher, Ollama shim, OpenAI clients | additive; `choices` length changes only when the client sends `n` |
| `serve/web/*` | service worker cache (`sw.js:28-46`, cache-first) | new `CACHE` name with every shell change |
| `BARO_CKPT_DIR` files | every baro-serve on the box, lane worktrees | identity check on load; auto-save only with `BARO_DISK_CACHE=1` |
| `docs/settings.toml` | `tools/settings-check`, `tools/profile`, face settings tab (`face/settings.mojo`), lane settings GUI generator, README table | one owner (T5), schema of the header |
| kernels | `tools/kernel-census` (`tools/ci-checks.sh:36-48`), `lane-merge` (wavewait capture) | T5 regenerates `docs/KERNELS.md` last; captures by T1 and T3 |
| GPU | foreign jobs under gpu-wait (cap 2) | every run queued, VRAM measured first |

## 7. Integrator checklist

1. Hooks left open in reports (spark shaping, compose mode, GUI wiring) closed.
2. `tools/ci-checks.sh` (settings gate, census), `.work/settings-check --readme`, `bench/preflight.sh`
   under the 24G scope, `./run-tests.sh` under gpu-wait (new tests registered by T5 in `run-tests.sh`).
3. End to end over HTTP on the lane-built server and engine: one request per row of 3.1; `timings`
   carries the read-back words of 3.3.
4. Browser look at the four GUI features on the lane tree.
5. Mistake lines of the five reports into `docs/rules.md`; Brain note and whiteboard; wiki line if any
   training happened (none planned).

## 8. Not in this lane

Gemma 3, Mistral, Phi-4 (no weights on disk). DoLa, PSV, regex, think budget on spark and gemma4
(refused by name). best_of ranking on the rows step. Shaping fields on the BARO_SEQS path. New fields
on the experimental Mojo front beyond item 14. `tools/baro` flags for the new knobs (lane easy owns it;
knobs work through the environment and profiles).
