# X5 gate protocol: cross-family latent fusion, frozen before any code and any run

> **Binding: [`bench/PROTOCOL-RULES.md`](../PROTOCOL-RULES.md).** P1: every parameter that defines an arm is read back
> from the running system and recorded BEFORE the timed run; no receipt, no arm. P4: no single-prompt number in a verdict.
> P16: failures are loud. P21: thinking ON, 16K window, 16K caps. Style of this file: `bench/coldcache-protocol.md`.
> Spec: `docs/design/xfuse.md` (commit `e607b7b`), section 7 is the contract this file writes out.
> Plan: `docs/plans/2026-12-02-cross-family-fusion.md` (phase X5). Owner of this file: lane t5.

Status of this file: commit 1 of lane t5, written before `miniagi/xfuse/` code and before any GPU run. It freezes
everything that exists today. Three things do not exist yet and are frozen by the **freeze block** (section 12), a
second commit that must land before the result run: the real bridge (X4), the engine and pack shas, the point
predictions after the pilot. The gate refuses to start while the freeze block holds a `TBD`.

## 1. Question

Does a trained row-wise bridge (v1, spec 6.2) carry usable content from a Llama-3.1-8B member into an Ornith-1.5-9B
speaker as a soft prefix, and how does that channel compare with the text channel and with the speaker alone?

v1 trains with no gradient through the speaker (spec D7). The plan line "CE on the speaker's continuation" is NOT met
by v1. This gate measures the v1 bridge only; a negative says nothing about a speaker-gradient bridge.

Prior: no latent arm in this repo has beaten its text control (latent skill, rule 1), and raw cross-family hidden
handoff failed at 24-27 of 120 against text 79 of 120 (E8, plan table). The gate is written to be able to say so.

## 2. Arms (six, one loaded preset, selected per request by `fuse.arm`)

The member runs ONCE per item with `keep: true`. Every latent arm reuses that `.bhid`, so the arms differ only in what
the speaker reads. The speaker is the same engine process for all arms of an item (no restart between arms).

| arm | `fuse.arm` | speaker reads | rules out |
|---|---|---|---|
| `speaker_alone` | `speaker_alone` | the conversation (frozen prompt, section 5) | nothing; the floor. The member does not run. |
| `text` | `text` | notes block of spec 3.4 step 4 with the member's own text (`share = all`) | latent beating a weak text channel |
| `latent` | `latent` | bridge rows of the member's own hidden rows (`xbridge apply`) | the arm under test |
| `latent_shuffled` | `latent` + `embeds_override` | the bridge rows of ANOTHER item of the same task (section 6, shift derangement) | any on-manifold prefix helps; the member's content is not what helps |
| `latent_nocontent` | `latent` + `embeds_override` | same row count as `latent`, every row `nu * Eh[filler]`, filler = the speaker token for one space (`xbridge control filler`) | extra slots or a position shift help |
| `latent_random` | `latent` + `embeds_override` | same row count as `latent`, iid Gaussian rows scaled to L2 norm `nu` (`xbridge control random`) | norm and slot count alone help |

Disclosed asymmetries (frozen, not fixed): (1) `latent_shuffled` has the donor item's row count, the other two
controls have the item's own count; (2) `text` carries the member's words, `latent` carries rows aligned to the
speaker tokens of the same words, so `text` is the strongest content channel and `latent` its lossy cousin;
(3) the `speaker_alone` arm sees no notes block, so its prompt is shorter than every other arm's.

Channel `both` is served by the coordinator and is outside the frozen six. Any `both` number is exploratory, printed in
a separate table, never in a verdict.

What each arm is for, as the reading order of a result: `speaker_alone` and `text` say whether the member helps at
all (P1). `latent` against the three controls says whether the rows carry content (P3). `latent` against `text` says
which channel wins (P2). A `latent` that beats `speaker_alone` but not `latent_random` is a norm or slot effect.

## 3. Item sets (frozen by id list and sha)

Source: `tools/latent-data.mojo` (file sha256 `5a011adcad0eaf1d4b7a624630aa65758384230ef4f569841c831d22d7eca1b6`, last
changed in commit `50cc3b0`; this lane does not change it), command
`latent-data build ~/Models/datasets/gsm8k/main GGUF OUT_DIR`. Item ids, ranks, answers and splits do not depend on
the GGUF passed (only the token-id columns do). The build ran 2026-12-02 and gave 15773 items.

| task | split used | ranks | N | id of the first and last | sha256 of the id list (one id per line, rank order, trailing newline) |
|---|---|---|---|---|---|
| gsm8k | `test` | 0 to 199 | 200 | `ge66` ... `ge568` | `79785daa955baae942e1312c68cee98fffe6c2e3df5ff86c9ba67a1d7665f89e` |
| multihop | `test` | 0 to 199 | 200 | `mh-test-0` ... `mh-test-199` | `da24fa2199243999dba7a2da9fb6eb7a6090824ca494a39801d83893258571ce` |
| pilot gsm8k | `val` | 0 to 49 | 50 | `gt5543` ... | `70a4545641d7ab53cb28802a0334c4becab573e010d18d93ab39a5c554f50631` |
| pilot multihop | `val` | 0 to 49 | 50 | `mh-val-0` ... | `0cc4201091e7fad68e089c9f7f98a16d9b10b0965cead62e136431afd9eb4c05` |

Tokenizer-independent shas that pin the whole build: `cut -f1-5 items.tsv | sha256sum` =
`818447c8b2fcb1d8e1a4556ee0a50e51208a330cbc5820e163378a786422fa88`; `gsm8k/test.jsonl` =
`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`; `gsm8k/train.jsonl` =
`17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`.

N: 200 per task, 400 pooled. The 300 test items per task that the build holds are reserved; ranks 200 to 299 are not
touched by this gate, so a later round can add items without re-choosing. The numbers 200 and 200 are chosen for the
budget (section 8), not from a power calculation: with 200 paired items an exact McNemar test at alpha 0.05 needs
roughly 6 discordant pairs in one direction and none against, or a split of about 18 to 7 or better; smaller
differences are reported as `ties`, and a tie is not evidence of no effect.

**Leak guard.** The real bridge (X4) trains on items of split `train` only. The gate computes the intersection of the
bridge's item list (`items.tsv` of the dataset directory, spec 6.6) with the 400 test ids and the 100 pilot ids; a
non-empty intersection is `FAIL leak` and the run does not start. Receipt `leak.txt` (empty on a pass).

**Multi-hop is synthetic** (invented words, 2 to 4 hops, 3 chains of facts shuffled together): the member cannot know
the answer from training, and a hop chain written out is exactly what a latent should carry. It is a probe of the
channel, not a claim about natural multi-hop text. GSM8K is the natural-language control task.

## 4. Checker

Final-answer exact match after the normaliser of `tools/latent-data.mojo` (`norm_answer`: strip, drop `,` and `$`, drop
trailing `.`), scored by the unmodified `latent-data score ITEMS GEN` (`score` per task, hit / total).

The scorer reads the first line of each generation. A thinking-ON generation is reasoning, then `</think>`, then the
answer. The gate therefore writes the GEN file as `id TAB answer_line`, where `answer_line` is built by one frozen rule
(implemented once, in the gate, and tested on one known-good and one known-bad generation before its first verdict):

1. take the speaker's text after the LAST `</think>` (the whole text when there is none and the finish reason is `stop`);
2. in it take the LAST occurrence of `Answer:`; `answer_line` = the rest of that line;
3. no `</think>` and finish reason `length`, or no `Answer:` found: `answer_line` = empty, scored wrong, and the item
   is counted in the `trunc` or `noans` column of its arm. Both columns are printed beside every arm's count.

A truncated reasoning chain is wrong, not void: a user who meets the product gets the same truncated answer.

## 5. Prompts (frozen text)

User message for every arm and for the member (one string, `{q}` = the item's `question` column, task text as in
`latent-data build`):

```
{q}

Work through it, then give the final answer on the last line as: Answer: <answer>.
```

No system message. The member (Llama-3.1-8B-Instruct, `think = none`) gets this message through its own template. The
speaker gets it through its own template with thinking ON (the template default of the Ornith pack; the template
bytes are in the arm file). `speaker_alone`: the message alone. `text` and the latent arms: the coordinator's notes
block and latent line of spec 3.4 step 4 in front of the last user message's text, exactly as the coordinator builds
them (no gate-side rewriting). The prompt template text of the coordinator is part of `arm_sha` through the preset
fields; its bytes are copied into the arm file.

## 6. Controls and seeds (frozen)

- Decode: greedy (`temperature 0`, no top-p or top-k), for member and speaker. Spec off for any request with `embeds`
  (the coordinator does this); the megakernel is off for a soft-prefix request (spec 5): this changes the engine path
  between `speaker_alone`/`text` and the latent arms. The path word of each request is read back and printed per
  arm; it is a disclosed property of the product, not a bug of the gate.
- Thinking: ON for every arm and for the member's template default; the report states the thinking state of every
  arm, from the template read-back.
- `max_tokens` 16000 on the speaker request and `max_member_tokens` 16000; `BARO_TMAX >= 16384` on every engine,
  read back from the ready line (`tmax`); int8 KV (`BARO_KVQ=int8`) where f32 does not fit, `kv` read back and printed.
- `latent_shuffled`: items of one task in rank order `0..199`; item `i` reads the bridge rows of item `(i + 18) mod 200`
  (shift `18 = 1 + 20261202 mod 199`, a derangement: no item reads its own rows). The donor's `.bemb` is the donor's
  own `latent`-arm file, produced in the same chunk run when the donor is in the chunk, otherwise by re-running
  `xbridge apply` on the donor's kept `.bhid` (deterministic CPU, same bytes). A chunk of 25 items therefore keeps the
  `.bhid` of all 200 items of its task until the task is complete.
- `latent_random`: `xbridge control random SEED N_TOK NU SPEAKER_PACK OUT.bemb`, `SEED = rank` for gsm8k and
  `1000 + rank` for multihop, `N_TOK` = the `latent` arm's row count for that item, `NU` = the bridge's `nu`.
- `latent_nocontent`: `xbridge control filler SEED N_TOK NU SPEAKER_PACK OUT.bemb`, seed 0, same `N_TOK`, same `NU`.
- Bridge dropout, sampling and any other stochastic path: none in the serve path.
- Order of requests inside a chunk item: member run, then arms in the fixed order `speaker_alone, text, latent,
  latent_shuffled, latent_nocontent, latent_random`. Arm order is the same for every item (no alternation: the
  engines are deterministic and carry no cross-request state; the same-request determinism check of section 9 is the
  test of that claim).

## 7. Read-back list (on EVERY request; a request without it voids its item)

Read from the running system or the response, never from the preset, per P1:

| field | source |
|---|---|
| speaker `tmax`, `kv` | ready line, `fuse.speaker` of the response (spec 3.5) |
| member `tmax`, `kv`, `hidden_layer`, `hid_rows`, `soft_rows`, `truncated`, `bridge`, `bridge_sha` | `fuse.members[]` of the response |
| path word of the speaker (launch / mega, spec on or off) | engine log line of the request |
| fail word of the speaker and of the member | engine `done` line and log (a NOT-RESIDENT early exit is silent otherwise) |
| `arm`, `channel`, `arm_sha` | `fuse` object of the response |
| finish reason, prompt tokens, generated tokens | response `usage` and `finish_reason` |
| soft pad count in the encoded speaker prompt equals `soft_rows` | response (`fuse_soft_pad_mismatch` otherwise) |
| engine and pack sha, binary sha | `identity.json` `pack_sha256`, `sha256sum` of the engine binary at chunk start |
| `vram_mb`, `gtt_used_mb` | status block; `gtt_used_mb` grown by over 256 MB since load voids the chunk |

A latent arm whose member `hid_rows` is 0, whose `soft_rows` differs from the `.bemb` `n_tok`, or whose `bridge_sha` is
not the freeze block's, voids the item for ALL arms (the item is dropped from every arm and from every test, and the
drop is listed). The count of dropped items is printed first in the summary; more than 5 dropped items of an arm's
200 is `FAIL void`, not a verdict.

## 8. Chunks, queue, budget

- A chunk = 25 items of one task (8 chunks per task, 16 in all), every arm for each item. One `gpu-wait run
  --shared --vram N --timeout S` job per chunk, env inside the queued command (`env K=V`; gpu-wait drops the env and
  stdin). N comes from `pack-fit` of both packs with the measured free VRAM printed first.
- A done marker per chunk: `.work/xfuse/x5/<run id>/<task>/chunk-NN.done`, holding the sha256 of the chunk's result
  file and the read-back table. A re-run skips a chunk with a valid marker and re-runs a chunk without one. The result
  run never reads a chunk written under another `arm_sha`.
- One engine pair loaded for the whole run, no restart between chunks unless the read-back says GTT spill. Two
  engines at most (gpu-wait cap 2; 4 or more HIP processes corrupt results).
- Budget (stated before queueing, from the pilot's measured seconds per request, not from a guess): 400 items, 6
  speaker requests plus 1 member request each = 2800 requests, thinking ON, up to 16000 tokens each. The pilot's
  tokens per request gives the GPU-minute estimate; the gate prints `chunks x items x requests x (load + compute)`
  before the first job.
- Never edit the gate script, the preset, the bridge or an engine binary while a chunk is queued or running (bench-gates
  rule #27); edit a copy under `.work/`.

## 9. Gate must be able to fail (checked before the pilot, receipts kept)

1. A stub speaker that always answers the gold answer scores 400 of 400 on every arm; a stub that answers a fixed
   wrong string scores 0 of 400. Both through the real checker and the real McNemar code.
2. A stub where `latent` equals `latent_random` byte for byte gives `no_content_signal`, exit 0 as a verdict, not a
   pass.
3. A request whose response lacks one read-back field voids its item (inject one).
4. Same-request determinism: one item, one arm, twice, same generated text. A difference stops the run
   (`FAIL nondeterministic`), because the arm-order claim of section 6 depends on it.
5. Bridge identity: `xbridge apply` on the same `.bhid` and spans twice gives the same `.bemb` sha256.
6. Reverse arm: the `.bemb` of ANOTHER task's item through the same speaker request changes the generated text on at
   least one of five items (an inert soft prefix would not).

## 10. Tests, predictions, verdict

Paired, exact McNemar (two-sided binomial on the discordant pairs, alpha 0.05, no continuity correction) per task and
pooled. Pairs are items; both arms must be present for the item (section 7). Reported with every test: discordant counts
`b` (first arm only correct) and `c` (second arm only correct), the exact p, and the Holm-adjusted p within each
family of tests, for information only: the verdict uses the unadjusted alpha of the spec on the POOLED set and the
per-task tables are exploratory (they may disagree; a disagreement is printed, never smoothed).

| family | tests |
|---|---|
| content signal | `latent` above `latent_shuffled`; above `latent_nocontent`; above `latent_random` |
| channel | `latent` against `text` |
| helpfulness | `text` against `speaker_alone`; `latent` against `speaker_alone` |

"Above" means more correct AND the exact test significant. Counts without significance are `tie`.

**Direction predictions, frozen now (before the pilot, before any run):**

- P1 `text >= speaker_alone` (the member's notes do not hurt; a member of similar size is weak or strong per task).
- P2 `latent < text` (v1 has no receiver gradient; the plan's X3 objective is not met).
- P3 `latent` above all three latent controls (the content signal; the sole prediction that is a claim about the bridge).
- P4 `latent_random` and `latent_nocontent` at or below `speaker_alone` (norm and slots alone do not help).

Each prediction is reported met or missed with its numbers; a miss is reported, never re-cut. There is no
minimum-gain line and no adoption threshold: a change that is in the right direction and significant is reported at any
size, and a low number means optimise the bridge, not drop the lane.

**Verdict words** (computed on the pooled 400 items, in this order, first match wins):

1. `no_content_signal`: P3 fails for at least one control (`latent` is not significantly above it).
2. `beats_text`: `latent` significantly above `text`.
3. `below_text`: `latent` significantly below `text`.
4. `ties_text`: none of the above (no significant difference between `latent` and `text`).

Words 2 to 4 are reached only with a content signal. A preset whose channel is `latent` and whose verdict is
`no_content_signal` is shown with that word on the GUI badge: the badge shows the counts and the word, whatever they are.

## 11. Exploratory pilot (EXPLORE=1) and the point predictions

The pilot is the full gate machinery on the VAL splits of section 3 (50 items per task, 100 in all), every arm, the
real bridge, 16K, thinking ON. `EXPLORE=1`: verdict capped at `UNVERIFIED`, exit code 3, never PASS, never written to
`[measured]`; the TEST ids are not read by the pilot (the gate refuses a pilot whose item list shares an id with the
test list). Receipts under `exchange/receipts/xfuse/x5/pilot/`.

The pilot gives: seconds per request and tokens per request per arm (the budget of section 8), the void rate, the
`trunc` and `noans` columns, and the per-arm correct counts on 100 val items.

Rules decided now:

- If `speaker_alone` scores at or above 95 percent on the pilot of a task, that task cannot show a gain: a harder set of
  that task is frozen by a new commit (new ids and shas in this file's freeze block) and the pilot is repeated on it. The
  test ids are not looked at to choose the harder set.
- Point predictions per arm (correct count of N out of 200 per task, a range, not a point) are written into the freeze
  block by the commit that follows the pilot, BEFORE the result run. They are made from the pilot's val counts and
  nothing else. A prediction written after the first test chunk is void and the run is UNVERIFIED.
- The pilot's val counts are not part of any verdict.

## 12. Freeze block (second commit; the gate refuses a run while any field is `TBD`)

| field | value |
|---|---|
| preset file and sha256 | TBD (`profiles/fuse/qwen-llama.toml`, channel `latent`, `hidden_layer` 30) |
| `arm_sha` of the preset (spec 3.6) | TBD |
| bridge `.xbr` path and `bridge_sha` | TBD (X4: trained on engine dumps, `src=engine`, never `src=llamacpp`) |
| bridge training items file sha, leak guard result | TBD |
| speaker engine binary sha256, pack `pack_sha256` (Ornith-1.5-9B kq) | TBD |
| member engine binary sha256, pack `pack_sha256` (Llama-3.1-8B Q4_K_M) | TBD |
| `latent-data` blob sha256 at the run commit | TBD (expected `5a011adcad0eaf1d4b7a624630aa65758384230ef4f569841c831d22d7eca1b6`) |
| speaker template read-back (thinking state) | TBD |
| speaker and member `tmax`, `kv` | TBD |
| pilot receipt path and pilot counts | TBD |
| point predictions (per arm, per task, correct out of 200, range) | TBD |
| GPU-minute estimate from the pilot, `gpu-wait list` before | TBD |
| LACT profile and clocks of the card, desktop VRAM before start | TBD |
| gate script path and sha256, tested per section 9 | TBD |

## 13. What the gate writes

Per arm of a complete run, to `exchange/receipts/xfuse/x5/<run id>/` (small text only): `arms.tsv` (one line per
request with every read-back of section 7), `gen/<arm>.tsv` (the `id TAB answer_line` files), `score-<arm>.txt` (the
output of `latent-data score`), `tests.tsv` (every test of section 10 with b, c, p, Holm p), `void.tsv`, `leak.txt`,
`freeze.sha` (sha256 of section 12 as committed), `SUMMARY.txt` with the verdict word and the P1 to P4 lines (met or
missed with the numbers), the thinking state of each arm, and the exit code.

Writes `[measured]` (spec 2.2) into the preset file of the LOADED preset only when the run is complete (all 16 chunks
have markers under the freeze sha) and every read-back is present:

```
[measured]
arm_sha = <recomputed, spec 3.6>
date, commit = <HEAD of the run>
receipt = "exchange/receipts/xfuse/x5/<run id>"
n = 400
verdict = <word of section 10>
[measured.correct]   speaker_alone, text, latent, latent_shuffled, latent_nocontent, latent_random   (out of n, pooled)
```

A partial run, a pilot, an `EXPLORE=1` run, a void rate above the limit: no `[measured]`, exit 3 or non-zero, the
receipt says which. The HTTP preset save never writes `[measured]` (spec 3.6); this gate is its only writer, and the
gate script lives outside the artifact under test.

## 14. Order of work and what stays open

```
this file -> pilot machinery stubs (section 9) -> real bridge (X4) -> EXPLORE=1 pilot on val -> freeze block commit
          -> result run (16 chunks) -> summary and badge -> report with every miss
```

Open and not narrowed here: (a) the gate script itself (`bench/xfuse/x5-gate.sh`) is not in lane t5's file list; this
file is its contract and a later task owns the script; (b) a bridge with a gradient through the speaker (spec 10, item
1) is a different arm set and a different protocol file; (c) the `both` channel; (d) the third member (Forge-1
Gemma-4-E2B) is not in this gate.

Disclosures that go next to any result: v1 objective (section 1); synthetic multi-hop (section 3); engine path
differs between soft-prefix and plain requests (section 6); donor row count of `latent_shuffled` (section 2); N of 200
per task is a budget, not a power figure (section 3).
