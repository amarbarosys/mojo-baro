# Features guide

What each feature of the 2026-12 features lane does, how to ask for it with `curl`, and which settings belong to it.
Every request field is also a setting named `sampling.<field>` in `docs/settings.toml` (the settings page of the web GUI
lists them with a one-line summary and a longer help text); every environment knob has its own entry there.
The contract between the parts is `docs/design/features-lane.md`; the lane reports are `docs/lanes/2026-12-02-features-*-report.md`.

All examples assume a server on `127.0.0.1:8080` and use `max_tokens` 16000, the repo floor. Add
`-H 'content-type: application/json'` to each call (shown once here as `$H`):

```sh
H='content-type: application/json'
U=http://127.0.0.1:8080
```

Status as of the last check of this file (2026-12-02): "in HEAD" means committed on `lane-features`; "not landed" means
the builder had not committed it yet and the settings entry may be removed by the integrator. A feature that is in HEAD
is not thereby verified: the check named in the lane report is. Engines that do not implement a field refuse it with
an error line that names the key; they never ignore it silently. Hints (`priority`, `jump_forward`, `draft`) are never refused.

## Logit shaping (items 1 and 2)

Fields: `logit_bias`, `typical_p`, `top_n_sigma`, `dynatemp_range`, `dynatemp_exponent`, `dry_multiplier`, `dry_base`,
`dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`, `xtc_probability`, `xtc_threshold`.
Order inside one token: penalties, logit_bias, DRY, top_n_sigma, typical_p, XTC, dynatemp, then the existing sampler
(grammar mask, top_k, top_p, min_p, draw). llama.cpp puts typical_p and XTC between top_k and top_p; equal numbers give a
different distribution here. A shaped request leaves the folded head and runs without speculation, so it is slower than a
plain one (cost per token unmeasured; the sample lane report carries the number). Dense and MoE engines on the m = 1 path
only; `BARO_SEQS` engines and gemma4 refuse the keys; spark applies them only where its spark step landed.
In HEAD (commits `16ece35`, `be00236`); the spark hook is not landed.

```sh
# ban a token and discourage loops
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"Write a limerick about a cat."}],
  "max_tokens":16000,"temperature":0.8,"seed":7,"logit_bias":{"1234":-100},"dry_multiplier":0.8,"xtc_probability":0.5}'
```

The done line (`timings.shape`) names the stages that ran, for example `"bias,dry,xtc"`. If the word is absent, nothing ran.

## Prompt lookup, suffix drafts, jump-forward, think budget, priority (items 3, 4, 8, 12, 21)

Fields: `draft` (`auto`, `mtp`, `ngram`, `suffix`, `off`), `jump_forward`, `think_budget`, `think_entropy`,
`think_entropy_run`, `priority`. Knobs: `BARO_NGRAM`, `BARO_SUFFIX`, `BARO_SUFFIX_MIN`, `BARO_SUFFIX_TOKENS`,
`BARO_SUFFIX_FILE`, `BARO_JUMP_FORWARD`, `BARO_THINK_BUDGET`, `BARO_PREEMPT`. Read-back words in `timings`:
`draft_src` (drafted and accepted per source), `gforced`, `think_tokens`, `think_forced`, `preempted`.

```sh
# close the thinking span after 2000 tokens, then answer
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"Is 1009 prime? Think first."}],
  "max_tokens":16000,"think_budget":2000}'
# an interactive request outranks a batch job (priority 0..9, default 5)
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16000,"priority":9}'
```

Speculation may overshoot `think_budget` by up to the draft width. The entropy rule needs the unfolded head and m = 1,
so it costs speculation for that request. `priority` parks a lower request only with `BARO_SEQS` above 1 and `BARO_PREEMPT=1`.
The loop lane's engine hooks are in HEAD (commits `abc512c`, `1e13247`, `c5111d9`) but the gates named in its report decide
whether any of them is faster; none is a default.

## Regex constraint (item 5)

Field: `regex` (alias `guided_regex`), at most 4096 bytes, not together with `response_format`. The reply must match the
whole expression and the engine stops when the match can end. Single-sequence dense and MoE engines only.

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"A date in 2026, ISO form."}],
  "max_tokens":16000,"regex":"2026-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"}'
```

## More than one reply: n, best_of, self-consistency (items 6 and 7)

Fields: `n`, `best_of`, `sc_n`, `sc_extract`; knob `BARO_MAX_N` (default 8). `n` replies use seeds `seed + i`; `usage` is the
sum over rows; each choice has its own `timings`. With `stream`, the rows run to the end and the choices arrive as one burst.
`best_of` above `n` ranks by mean token logprob and needs a single-session engine (400 `best_of_needs_single_session`
on a `--parallel` engine). `sc_n` needs a temperature above 0.

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"17 * 23? Answer with the number only."}],
  "max_tokens":16000,"temperature":0.7,"sc_n":5,"sc_extract":"last_number"}'
# the reply carries baro.self_consistency = {n, winner, agreement, votes, answers}
```

In HEAD (commit `fb7445a`). Cost is n (or best_of, or sc_n) times the tokens.

## Logit PSV and DoLa (items 9 and 10)

Fields: `psv_scale`, `psv_seed`, `fuse_mode` 4 (vote) for fuse groups on a `--parallel` rows step; `dola_layer`, `dola_alpha`,
`dola_beta` on the single-sequence launch path (one extra head GEMV per token, no megakernel). Both are experimental;
neither has a quality claim. In HEAD (PSV `d5bfd7f`, DoLa `79e8f0e`); the quality numbers are in the sample lane report.

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"Name three rivers."}],
  "max_tokens":16000,"dola_layer":20,"dola_alpha":1.0}'
```

## Token cascade (item 11)

Fields: `cascade`, `cascade_threshold`, `cascade_span`. Server: `BARO_CASCADE_ENGINE` and `BARO_CASCADE_PACK` (or `--cascade-engine`,
`--cascade-pack`) with the same tokenizer as the main pack. The small model writes while its token probability stays at or
above the threshold; below it the big model writes `cascade_span` tokens. `timings.cascade` counts both sides. In HEAD
(commit `bd4416d`); the real-pair check is in the front lane report.

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"Explain RAID 5."}],
  "max_tokens":16000,"cascade":true,"cascade_threshold":0.6,"cascade_span":8}'
```

## Disk prefix cache (item 13)

Knobs: `BARO_DISK_CACHE=1`, `BARO_DISK_CACHE_MIN` (1024 tokens), `BARO_DISK_CACHE_TTL_S` (7 days), `BARO_DISK_CACHE_EVERY_S` (60).
After a long chat prompt a background task saves the prefix state to `$HOME/.cache/baro/prefix/<pack identity>/`; the next turn
of the same conversation restores it, also after a server restart. Read it back from the reply: `state_source` is `auto` and
`usage.baro.cached_tokens` (also `usage.prompt_tokens_details.cached_tokens`) is above 0. A different pack ignores the files.

```sh
BARO_DISK_CACHE=1 tools/baro serve MODEL.gguf --port 8080
```

## Anthropic prompt caching (item 14)

`POST /v1/messages` on the Mojo front (`baro-front`) accepts `cache_control: {"type": "ephemeral"}` (optional `ttl` of `5m` or
`1h`) on tool definitions, `system` blocks and message content blocks, at most four (a fifth is a 400). The front renders the
prompt cut after each marked block and turns the common prefix with the full prompt into a token position; the positions go to
the engine as checkpoint hints (`ckpt`), so the next request with the same prefix restores it. `usage` reports
`cache_read_input_tokens` (what the engine restored), `cache_creation_input_tokens` (the part of the last breakpoint it had to
prefill) and `input_tokens` (the rest). On the OpenAI shape, `usage.prompt_tokens_details.cached_tokens` sits beside `usage.baro`.
A streamed reply carries the full usage in `message_delta`; `message_start` still shows the whole prompt as `input_tokens`,
because the engine reports what it restored only when it is done. The engine restores the last checkpoint at or before a breakpoint, so a few tokens after it (16 in the check) still count as creation on the second call. Anthropic's top-level `cache_control` shortcut is not read.

```sh
BODY='{"max_tokens":200,"system":[{"type":"text","text":"You answer in one sentence.","cache_control":{"type":"ephemeral"}}],
  "messages":[{"role":"user","content":"What is a GPU?"}]}'
curl -s $U/v1/messages -H "$H" -d "$BODY"   # first call: cache_creation_input_tokens > 0
curl -s $U/v1/messages -H "$H" -d "$BODY"   # second call: cache_read_input_tokens > 0
```

## YaRN and KV eviction on spark (items 15 and 16)

Knobs: `BARO_YARN_FACTOR`, `BARO_YARN_ORIG_CTX`; `BARO_KV_EVICT` (`off`, `snap`, `recent`, `random` for benchmarks only),
`BARO_KV_SINK`, `BARO_KV_EVICT_KEEP`, `BARO_KV_EVICT_WINDOW`. Spark models only. YaRN factor 1 is the old code path byte for
byte. Eviction lets generation run past the KV window without a re-prefill; `timings.evicted` and `timings.kv_kept` count what
it dropped and kept, `ready.yarn` names the factor in effect. Not landed at the time of writing; the spark lane preregistration
(`bench/feat/spark/prereg.md`) sets the bars.

```sh
BARO_KV_EVICT=snap BARO_KV_SINK=4 tools/baro serve SPARK_MODEL.gguf --port 8080
```

## Energy per token (item 18)

Knobs: `BARO_ENERGY` (default 1), `BARO_POWER_PATH`, `BARO_POWER_MS`. `timings` gains `j_per_token`, `energy_j`, `watts_avg`,
`cpu_energy_j`, `energy_src`, `energy_shared`. The board reading includes every other job on the GPU, so it is the whole board
divided by the requests in flight. If the sensor cannot be read the fields are absent and `energy_src` is `none`; a zero is never
reported. In HEAD (commit `fa6ed8d`).

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16000}' | grep -o '"j_per_token":[0-9.]*'
```

## Batch jobs and rerank (items 20 and 23)

Batch follows the OpenAI Batch API subset: `POST /v1/files`, `POST /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel`,
and `POST /v1/batch` with a raw JSONL body (upload and create in one call). Files live under `BARO_BATCH_DIR`; `BARO_BATCH_CONC` sets
the requests in flight; every line runs at priority 0 so interactive requests go first; a restart resumes from the lines already
written. Rerank scores documents by embedding cosine (`bge-small-en-v1.5`); `BARO_RERANK_MODEL` (cross-encoder) answers 501 because
it is not built. Both in HEAD (commit `50462af`).

```sh
printf '%s\n' '{"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"messages":[{"role":"user","content":"hi"}],"max_tokens":16000}}' \
  | curl -s $U/v1/batch --data-binary @-
curl -s $U/v1/rerank -H "$H" -d '{"query":"gpu","documents":["a gpu draws triangles","bananas are yellow"],"top_n":1}'
```

## Multi-LoRA (item 22)

Field `lora` (`"name"`, a list of names, or `[{"name":..,"scale":..}]`, up to four, scale -4 to 4), knob `BARO_LORA=name=path,...` at engine
start. Spark engine only; a LoRA request prefills token by token, slower than a batched prefill. `/props` lists the loaded names.
Not landed at the time of writing.

```sh
curl -s $U/v1/chat/completions -H "$H" -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16000,"lora":[{"name":"style","scale":0.8}]}'
```

## CORS for a second server (needed by the compare panel)

Knob `BARO_CORS_ORIGINS` (or `--cors-origin ORIGIN`, repeatable): exact origins that may call the API from a browser page; a listed origin
gets `Access-Control-Allow-Origin` with that origin and OPTIONS answers 204. There is no wildcard, on purpose: a wildcard would let any
web page in your browser drive the local model. In HEAD (commit `fb7445a`).

## The Lab panel in the web GUI (items 25 to 28)

Open the chat page of `baro-serve` (`http://127.0.0.1:8080/`) and press **Lab** in the header. Four tabs, all saved in this browser
(`localStorage` key `baro.feat.v1`) and none needed for plain chat:

- **Heatmap**: each token of the next replies is coloured by the probability the model gave it (red = unsure). Press **Heatmap** under a reply
  to switch the view; hover, tap or use the arrow keys to see the top 5 alternatives with their probabilities and an entropy bound. The page
  sends `logprobs: true, top_logprobs: 5`, which takes the request off the folded head (slower, unmeasured; refused by a `--parallel` engine).
- **Confidence**: a badge under each reply with the geometric mean probability of the answer tokens (thinking excluded), the lowest token and
  the count under 0.5. Green from 0.85, amber from 0.6, red below. With `sc_n` set it shows the vote agreement instead.
- **Compare**: one message to two servers (A is the address in Settings, B a second address, or leave B empty to run twice on A with different
  extra fields) with time to first token, tokens per second and J/token per column. B on another origin needs `BARO_CORS_ORIGINS`.
- **Steering**: a preset names a bank file, layer, row and scale; with "Send steer" on, every request carries
  `steer: {"bank": ..., "layer": ..., "row": ..., "scale": ...}`. The engine must run with `BARO_STEER_SERVE=1`, otherwise the server's
  error text is shown as the reply. Presets can be exported and imported as JSON.

## Gemma 4 serving (item 29)

`serve/gemma4.mojo` serves Gemma-4-E2B with the sampling fields temperature, top_k, top_p, min_p and seed; the other shaping keys are refused.
Gemma 3, Mistral and Phi-4 are not on disk and the lane's no-download rule skipped them. In HEAD (`df147c6`).
