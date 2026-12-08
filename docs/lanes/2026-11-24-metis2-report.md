# Metis 2 night report (2026-11-24)

> **Correction (found after the gates):** the shuffle step that built the Metis 2 new-data corpus (434 MB code, CoT,
> dialogue, ask) and the S1 / S2 behaviour data used `tr` with `\x` escapes, which GNU tr does not support: every `e`
> became a newline and every episode end was lost. Metis 2 trained on the clean 1.31 GB older text plus 434 MB of garbled
> new text. Held-out bpb (older text types) stands; the skill gates (asks, phonegate) measured a model that never saw
> readable skill data, so they say nothing yet about W3 or tok4. S2b reruns S2 on rebuilt data; the corpus is rebuilt
> with a count gate (docs/rules.md, SINDEX tooling 2026-11-24).

Live journal: https://claude.ai/artifact/KMjqSVDu4kk4Xaw7mWdKPv (art.amarbaro.com publish blocked: prod-art token
missing in the container). Rules and todo: `docs/plans/2026-11-24-metis2-night-todo.md`. Prereg:
`docs/plans/2026-11-24-metis2-prereg.md`. All numbers are real runs unless marked.

## What Metis 2 is
- Shape **W3**: d2048, 3 layers, 32 heads of 64, FF 5632, V 12288: 175.2M parameters (2.4x the champion's 72.6M).
  Picked over depth L10 (d1024, 10 layers, 141.1M) by the frozen chunk-1 rule: held-out bpb 2.725 vs 2.778 at 2,200
  updates. Risk: one seed, early in training.
- Tokenizer **c4-a8** (tok4, codex + agy lanes): superbpe at V 12288, app rows 8x. Held-out bpb at equal bytes 1.560
  (seed spread 0.004) vs x4096 1.612 (spread 0.170). 6 of 6 phone tool names are single ids; 11.80 ids per tool call
  (-19.1%); -9.5% ids on the Metis 2 mix. Parity 7 of 7; apk tokenizers equal on the host, on-device still open.
- Data: the x4096 corpus text + 434 MB new open chat text (OpenCodeReasoning, OpenCoder, OpenMathInstruct-2, oasst2,
  AmbigQA); 498M ids. Permissive or open-model synthetic only.

## Speed
| item | result |
|---|---|
| step time, Metis 2 W3 | 276 ms per 16,384 ids = ~59k tok/s, ~51% MFU (6N FLOPs) |
| depth shape L10 | 275 ms at 137M = ~40% MFU |
| clock profile | AI-2700 -3.3% ms/update vs Training-Metis (ABCCBA), used for training, restored after |
| profile (L10) | GEMM fwd/dX 48%, flash attention 18%, elementwise 19%, dW 14% |
70% MFU is not reachable at d1024: GEMMs at ~71 TFLOPS hold 62% of the step, so zero non-GEMM time gives ~58%. Width
(d2048) took MFU from ~40% to ~51%. Kernel fusions (T5) were not started: the GPU trained Metis 2 instead.

## Training (10-minute chunks, held-out bpb after each, computed twice)
| update | held-out bpb |
|---|---|
| 2,200 | 2.725 |
| 4,400 | 2.317 |
| 6,600 | 1.946 |
| 11,000 | 1.723 |
| 22,000 | 1.524 |
| 33,000 | 1.428 |
| 35,200 | 1.428 (flat; cool-down from 36,000) |
| 41,800 | 1.349 |
| 45,000 (end) | **1.3337** |
Champion night 2 on the same 4 MB: 1.1735. Steady 276 ms per update for 3.5 h, no NaN, no stuck chunk.

## Gates (prereg, frozen before training)
| gate | Metis 2 | champion | verdict |
|---|---|---|---|
| 1 held-out bpb | 1.3337 | 1.1735 | **FAIL** |
| toolgate (56) | 48, but up to 136 calls in one message | 53 | reported |
| phonegate (64 / test 48) | 3 / 3 | 57 / 45 | reported (no phone sleep rounds yet) |
| 3 ask check (20 ambiguous / 5 clear) | 0 / 0 | 0 / 0 | **FAIL** |
**Verdict: Metis 2 does not replace the champion.** It stays a checkpoint (`.work/metis2/run-w3`, GGUF
`.work/metis2/final/metis2.gguf`, sha d46cc51be7b27724), resumable.

## S1 short fine-tune (tried after the gates): HARMS, discarded
600 updates at lr 1e-4 on app-tool rows + ask episodes x4 + oasst2 (9.7M ids). Held-out bpb 1.334 -> 1.418, ask 0/20,
phonegate 3 -> 0, toolgate 48 -> 23; only the runaway was fixed (max 1 call per message). Replies loop on template
fragments: the stage mixed three chat renders. Rule: a behaviour stage uses one render (metis.jinja) and the frozen-base
expert recipe.

## S2 behaviour stage (one render, frozen-base experts): partial, kept
Every row under the app system turn, base frozen (byte-equal after), rank-64 experts merged, 600 updates. Held-out bpb
1.3348 (pass, +0.001), toolgate 47/56 with at most 1 call per message (pass: the runaway is fixed with no loss), phonegate
5/64 (miss, bar 20), asks 0/20 under the app system turn (miss). S2 is now the Metis 2 checkpoint
(`.work/metis2/s2/run/m/params.f32`, GGUF sha 7c0dbca953b7cc81). Asks stay at 0 because replies are empty: the model
thinks without closing `</think>`. That is the next blocker, not the ask data.
Checked without training: S2 served with thinking off (`--reasoning-budget 0`) still asks 0/20, with and without the app
system turn; most replies stay empty, the rest are calc calls or a call to a tool that is not in the app list
("baseline"). So a think cap alone does not fix asking. Empty replies with thinking off suggest the served render and the
training render differ (the model ends its turn at once); the next step compares the two renders byte for byte before
any more training.

## Why, and what next
- Held-out text is the older source types. Metis 2 spent a quarter of its ids on new chat data; 2.4x the parameters on
  ~550M older-type ids did not pass a 72.6M model trained and slept on them.
- Asking did not emerge: AmbigQA is 0.2% of the corpus. Metis 2 answers asks with calc / brain_ask calls (old tool rows)
  or thinks without closing `</think>`.
- Tool runaway (136 calls in one message) is still the x4096 failure mode.
- Next, cheapest first: (1) a short SFT / sleep stage on Metis 2 with ask episodes, app-tool episodes and one-call-per-
  message rows (checkable by the existing gates); (2) more tokens before any further size step; (3) the L10 depth arm to
  45,000 updates for the width-vs-depth answer at full length.

## Also tonight
- Self-STaR rounds 1 and 2: null / not exercised (system-turn hint does not steer 73M Metis).
- Recipe sweep and soup: null; seed noise floor is 2 test items.
- tok4 stage A: null (all arms within 1%); app rows were dropped as duplicates (fixed in the lanes with :dup).
- Disk filled by probe checkpoints (12 GB free at the low point); fixed, rule + SINDEX lesson.
