# Lane tool-parity report (2026-11-21)

Spark toolgate 0/56 was retrieval, not rendering: `tools/baro serve` defaults `BARO_NEURONS=1` and appended about
1.2 KB of notes to every user turn. With retrieval off, the prompt bytes and ids are equal on all three engines
(llama-server, tools/baro serve, baro.apk on the Flip4) for every case: 56 toolgate, 8 app, 55 turn-2. The toolgate
bar still FAILS on baro: same calls 52/56 against llama Q8_0 (bar 54), used 52 vs 50 (bar: within 1). Two misses are
decode divergence on identical prompt ids, one is a parser difference on a broken call, one is a loop row.

Brief `.work/2026-11-21-tool-parity.md`; prereg `docs/plans/2026-11-21-tool-parity-prereg.md` (frozen bdfcf74,
deviations 1-3); receipts `.work/parity/` in the lane worktree.

## Fault 1: the render path
- Cause: `tools/baro` line 299 exports `BARO_NEURONS=1`; `serve/src/main.rs` (Rust front, not `serve/front/api.mojo`)
  appends the brain-ask hits to the last user turn. serve.log: `neurons: 1187 chars`, render 1855 chars for the
  562-char minja render (1293 = 1187 + 106 wrapper). The template and tokenizer were never at fault.
- Fix: `metis-chat.sh` ENGINE=baro exports `BARO_NEURONS=0`, and every request body carries `neurons: false`
  (llama-server ignores it). New `POST /apply-template` on baro-serve returns the exact text and ids chat_once
  prefills (shared `render_chat`), the same endpoint llama-server has.
- Second hit of a documented trap (rules.md, baro-mcp): rule line and SINDEX entry added.

## Render parity (deterministic; every server bound its own port, logs checked)

| check | result |
|---|---|
| retrieval on, body without `neurons` (reverse arm) | 1/56 equal (baro 305-752 ids, llama 76-89) |
| `BARO_NEURONS=0` | 56/56 bytes + ids equal |
| retrieval on, body with `neurons: false` (precedence) | 56/56, 0 `neurons:` lines in the server log |
| turn 2 (assistant call + stored tool result) | 55/55 |
| app cases from w04 | 8/8 |
| host prompt_sha vs Flip4 prompt_sha | 64/64 turn 1, 55/55 turn 2 |

## Toolgate through both servers (greedy, real tools, PORT 8861, model read back)

The first set of runs (18:12-19:32) was on the shared port 8795 and is INVALID (deviation 3, `INVALID-8795.txt`).
The valid rerun of L8 equals the invalid one on 55/56 rows (row 42: same calls, other result text).

| arm | used | vs L8: same calls | first call | final text |
|---|---|---|---|---|
| L8 llama Q8_0 GPU (bar reference) | 50/56 | - | - | - |
| L8b (same-arm control) | 50/56 | 56/56 | 56/56 | 56/56 |
| B tools/baro serve (q8 pack, f32 act) | 52/56 | **52/56** | 52/56 | 27/56 |
| L8x = L8, slot clamp lifted (row 42 skipped) | 49/55 | 55/55 | 55/55 | 37/55 |
| B vs L8x (55 rows) | 51 vs 49 | **52/55** (bar 53) | 52/55 | 27/55 |

What the B misses are:
| row | case | class | receipt |
|---|---|---|---|
| 4 | tg-js-04 | decode divergence: same tool, other args | raw gen from equal ids diverges at token 67 |
| 55 | tg-web-05 | decode divergence: same tool, other args | raw gen diverges at token 18 |
| 12 | tg-js-12 | parser: an unclosed `<tool_call>` looping a path | llama's parser makes 4 `run_js {}` calls; baro returns no call and empty content |
| 42 | tg-brain-12 | loop: hundreds of brain_ask calls in one message | not runnable at full context under the 300 s job cap |

- Final text (B vs L8x, 55 rows, valid receipts): 27 equal, 11 share more than 10,000 chars before they drift
  (repetition loops), 17 differ within the first 2,000 chars. (A first split, 13/15, came from the invalid run; codex.)
- `used` is the toolgate score: the final answer shares a word with a real tool result (lexical), not correctness.
- llama-server sets `n_ctx_slot = min(-c, n_ctx_train) = 4096`; `--override-kv qwen3.context_length=int:32768`
  lifts it (deviation 1). It changes no call (L8x vs L8 55/55).

## Raw generation from equal prompt ids (no chat parser), 119 prompts

| pair | equal | prefix (one side hit its limit) | diverge |
|---|---|---|---|
| llama Q8_0 GPU vs baro | 88 | 19 | 12 |

| vs Flip4 (reply text, special tokens removed) | equal of 119 |
|---|---|
| llama Q8_0 GPU | 115 |
| baro | 107 |
| Xiaomi vs Flip4 (w04) | 64/64 turn 1, 55/55 turn 2 at max new 1024 |

The phone (llama.cpp ARM CPU, Q8_0) agrees with llama on GPU more often than baro does. What is observed: baro's
decode diverges from llama's on identical prompt ids (rows 4 and 55 at generated index 67 and 18). What is not
measured: whether the 26 packed q8 matrices equal llama's Q8_0 blocks byte for byte (spark-pack uses ggml's rule,
not compared), and the logit margin at the first divergence. Candidate cause: llama quantizes activations inside
Q8_0 matmuls, spark uses f32 activations (`act: float32`). Cheapest falsifier: compare the q8 blocks after undoing
the pack layout, then the top-2 logits at the first divergent token on both engines.

## K2 megakernel in serve: UNVERIFIED (not reachable)
`serve/spark.mojo` runs the megakernel only for `sm_on and not serve`, and only below `att_split_min`
(`BARO_ATT_SPLIT_T`, default 128 positions). A Metis tool prompt starts at 76-89 tokens and grows. Wiring it needs
chunked launches with host stop checks and split attention past 128: kernel work for a fable lane.

## Next (decisions, not done here)
1. Numerics (rows 4, 55): an int8-activation path in spark would run llama's math; measure the flip count on the 119
   raw prompts before choosing it over a forced-agreement bar.
2. Parser (row 12): baro drops an unclosed tool call and its text; llama invents a call with `{}` args. Parity means
   copying llama's rewrite; correctness argues for neither. API behaviour change: Mario's call.
3. Loops (rows 2, 12, 42, turn-2 runaways) are a model fault on every engine: cap calls per message in the harness
   and train on single calls (morning note item 2).
4. K2 serve wiring (fable lane) only if spark stays the Metis serving engine after (1).

## Process
- Partners reviewed the prereg before the freeze (`*.codex.md`, `*.agy.md`); folded in: Q8 reference arm, health
  guard, precedence and multi-turn checks, raw-text compare. Report reviews: codex (`*.md.codex.md`: bar FAIL
  confirmed from receipts; final-text split was from the invalid run, fixed; causal claim narrowed) and agy
  (`*.agy.md`: recommends accepting 52/55 and keeping baro's drop of a broken call). Accepting the margin would move a
  frozen bar after the run: that is Mario's decision, not this lane's.
- Port collision: 13 parts invalidated and rerun; 9ab7029 (aa5d6d2 cherry-picked) refuses a busy port on both engines
  and reads the model back (llama `/props`, baro `port bound` in its own log).
- The Xiaomi (Mario's phone, keep state by policy) was used by w04 for the phone column.
- Commits: 26bdafa, ce4cd1c, bdfcf74, 8e7cfaf, eb12ba1, 9ab7029, 05fd156, and the report commit.

## run-tests (2026-11-22, after merging main, b3a9277)
`./run-tests.sh` under `gpu-wait run --timeout 1500 --vram 22 --mem 16`: `PASS run-tests: all tests, pack .work/engine-pack-q4`, EXIT=0. Last lines of the log:
```
PASS: 5 (test_liblatentos.mojo (memfd seal/map + LatentHeader round trip) test_latent_engine.mojo (checkpoint + KV page mint/seal/ingest) test_identity.mojo (U3: identity refusal, one negative control per field) test_latent_c_abi.c (C/NDK ABI contract) gpt.mojo vs Python oracle)
FAIL: 0 (none)
PASS run-tests: all tests, pack .work/engine-pack-q4
EXIT=0
```
