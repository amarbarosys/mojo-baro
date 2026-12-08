# Metis 2 (prereg, 2026-11-24, frozen before the first update)

Mario: double the parameters, train on the tokens we have plus the best open data, coder + CoT + people + asks when
unsure; 10-minute chunks checked between; sleep / surgery between chunks allowed. Todo and rules:
`docs/plans/2026-11-24-metis2-night-todo.md`.

## Inputs
- Tokenizer: the stage-B winner by held-out bpb (`docs/plans/2026-11-23-metis-tok4-prereg.md`): x4096 (V 8192) or
  c4-a8 (V 12288, `.work/tok4/agy/c4-a8/tok12288.json`, sha c1066e20). Ties go to c4-a8 (fewer ids: 498M vs 550M on the mix).
- Corpus `.work/metis2/corpus/{x4,c48}.u16`: the x4096 corpus text (1.31 GB) + 434 MB new chat text, episodes shuffled
  (OpenCodeReasoning 160 MB, OpenCoder snippets 160 MB, OpenMathInstruct-2 120 MB, oasst2 12 MB, AmbigQA 3.7 MB). The test
  split (last 0.5% of ids) lands in the new mix.
- Clock profile AI-2700 for training (A/B: -3.3% ms/update vs Training-Metis), restored after.

## Chunk 1: depth vs width, 10 minutes each, from scratch, same seed and corpus
- **L10**: d1024 L10 H16 FF2816 (136.9M at V 8192, 141.1M at V 12288), 275 ms/update at S2048.
- **W3**: d2048 L3 H32 FF5632 (170.9M at V 8192), 271 ms/update, ~51% MFU.
Pick = lower test bpb at equal wall time (10 min); ties to L10 (depth for reasoning).

## Then
The pick continues in 10-minute chunks (CHUNK, resumable), each checked: loss finite, bpb falling, step time within 5% of
chunk 1, VRAM (heaptide sample once). Optional between chunks: one sleep round or surgery arm only with its own control.

## Gates at the end (against the champion night 2, `.work/sleep/r2-n2.s1`, 72.6M)
1. Held-out bpb on 4 MB of unseen wiki/code/brain/papers tails (`.work/tok4/stageB/eval`): Metis 2 <= champion.
2. toolgate (56) and phonegate (64, test 48): reported; the champion has sleep rounds on the phone tools, Metis 2 does not
   yet, so a lower phonegate is expected and not a loss by itself.
3. Ask check: 20 AmbigQA-style held-out asks (validation split, never trained): Metis 2 asks a clarifying question in
   >= 10 of 20.
Prediction: gate 1 passes; ask check >= 10/20. Verdict: if gate 1 fails, Metis 2 stays a checkpoint and the champion
stays (Mario: report + keep both).

## Amendment 1 (before any gate run): ask check control
`.work/metis2/askcheck.jsonl` = 20 ambiguous AmbigQA validation questions (seed 3) + 5 clear controls. Gate 3 passes
only with >= 10/20 clarifying questions on the ambiguous set AND <= 1/5 on the clear set (a model that always asks fails).
Scoring: the reply asks back (contains "?" and either a numbered option list or "which"/"do you mean") before answering.

## Chunk 1 result (2026-11-24, 2,200 updates each, seed 1, c48 corpus, AI-2700)
| arm | params | ms/update | held-out bpb (x2, equal) | closure bpb |
|---|---|---|---|---|
| L10 d1024 | 141.1M | 269.5 | 2.7778 | 2.2592 |
| W3 d2048 | 175.2M | 275.9 | 2.7253 | 2.2571 |
Pick by the frozen rule (lower held-out bpb): **W3** (-1.9%, larger than its +2.4% time). Risk: one seed, 36M ids; wide
shallow models can lead early and lose later.

## Result (2026-11-24, W3, 45,000 updates, 737M ids seen, c48 corpus 498M ids; GGUF sha d46cc51be7b27724)
| gate | Metis 2 | champion night 2 | verdict |
|---|---|---|---|
| 1 held-out bpb (4 MB unseen) | 1.3337 | 1.1735 | **FAIL** |
| 2 toolgate (56) | 48 (max 136 calls in one message) | 53 | reported |
| 2 phonegate (64 / test 48) | 3 / 3 | 57 / 45 | reported (no phone sleep rounds yet) |
| 3 ask check (20 ambiguous / 5 clear) | 0 / 0 | 0 / 0 | **FAIL** |
Prediction (gate 1 passes, ask >= 10/20) missed on both. Verdict by the prereg: Metis 2 stays a checkpoint, champion stays.
Readings: (1) the held-out sources are the older text types; Metis 2 spent a quarter of its ids on new chat data and saw
~550M older-type ids with 2.4x the parameters, not enough to pass a 72.6M model trained plus slept on them. (2) Asking:
AmbigQA is 0.2% of the corpus; the model answers asks with calc / brain_ask tool calls from the old tool rows or thinks
without closing. (3) Tool runaway (136 calls in one message) is the x4096 failure mode, still present. Next levers: an
SFT/sleep stage on ask + app-tool episodes (small, checkable), a cap-per-message in the data, and more tokens before the
next size step.

## Amendment 2 (after the gates, before any SFT update): S1 short fine-tune stage
Start = Metis 2 final params. Data `.work/metis2/sft/sft.u16`: Baro app tool rows (one call per message, as phonegate
grades), AmbigQA ask episodes x4, 4 MB oasst2; shuffled. 600 updates, lr 1e-4, warmup 0, seed 1 (the sleep recipe without
experts). Gates rerun: ask check, toolgate, phonegate, held-out bpb. Prediction: ask >= 5/20 with clear <= 1/5, phonegate
>= 20/64, toolgate max calls per message <= 8, held-out bpb within +0.05 of 1.3337. Not a champion bid; a probe of whether
a short stage fixes the three behaviours.

## S1 result (amendment 2): HARMS
| gate | before S1 | after S1 | prediction | verdict |
|---|---|---|---|---|
| held-out bpb | 1.3337 | 1.4176 | within +0.05 | miss |
| ask check (20 / clear 5) | 0 / 0 | 0 / 0 | >= 5 / <= 1 | miss |
| toolgate used / max per message | 48 / 136 | 23 / 1 | max <= 8 | runaway fixed, use halved |
| phonegate (64) | 3 | 0 | >= 20 | miss |
Replies after S1 loop on template fragments (system-turn text, "<tool_call> assistant <think> This qu..."): the stage
mixed three renders (app rows with their own system turn, ask episodes with mine, oasst2) at lr 1e-4 on 9.7M ids and
broke the chat format. Verdict: S1 discarded; Metis 2 final (pre-S1) stays the checkpoint. Lesson: a behaviour stage
uses ONE render (metis.jinja, the served system turn) for every row, and a lower lr or the expert recipe (frozen base, KL).

## Amendment 3 (before any S2 update): S2 behaviour stage, one render, expert recipe
Start = Metis 2 final (pre-S1). Data `.work/metis2/s2/s2.u16` (14.9M ids): Baro app tool rows + AmbigQA ask episodes x4,
EVERY row under the one app system turn (metis-appdream SYS + tools line, as the app serves it); no oasst. Recipe = the A8
sleep recipe: frozen base, rank-64 experts, KL 1/3 to the start, merge, 600 updates, lr 1e-4, seed 1.
Gates: held-out bpb; toolgate; phonegate; ask check run under the same app system turn (ASKSYS = that turn; primary for S2,
the no-system run reported beside it). Prediction: held-out bpb within +0.05 of 1.3337; phonegate >= 20/64; toolgate max
calls per message <= 8 and used >= 40; ask >= 5/20 with clear <= 1/5.

## S2 result (amendment 3): partial, kept as the Metis 2 checkpoint
| gate | Metis 2 final | S2 | prediction | verdict |
|---|---|---|---|---|
| held-out bpb (x2, equal) | 1.3337 | 1.3348 | within +0.05 | pass |
| toolgate used / max per message | 48 / 136 | 47 / 1 | >= 40 / <= 8 | pass |
| phonegate (64 / test 48) | 3 / 3 | 5 / 4 | >= 20 | miss |
| ask check, app system turn (20 / clear 5) | 0 / 0 | 0 / 0 | >= 5 / <= 1 | miss |
Base frozen and byte-equal to the start (cmp). GGUF sha 7c0dbca953b7cc81. S2 fixes the tool runaway with no loss of bpb or
tool use, so it replaces the pre-S2 params as the Metis 2 checkpoint; it does not replace the champion. Asks: replies are
empty (the model thinks without closing </think>), so asking cannot show; the think block, not the ask data, is the
blocker. Next lever: rows that close the think block early (short think, then the ask or the call), and a think-length cap
in the served template, measured on the same ask check.

## Amendment 4 (before any update): S2b = S2 on corrected data
S1, S2 and the Metis 2 new-data corpus were garbled by a tr pipeline (docs/rules.md 2026-11-24; every `e` became a newline,
0 episode ends, 0 ask episodes in the S2 text). S2b reruns S2 exactly (same start = Metis 2 final pre-S2, same expert
recipe, same 600 updates, same gates) on the rebuilt `.work/metis2/s2/s2.txt` (21,996 episodes, 18,996 ask episodes,
counts checked). Predictions unchanged from amendment 3. S1 and S2 results stand as measured on garbled data.

## S2b result (amendment 4, corrected data): asking learnable, mix wrong
| gate | S2 (garbled data) | S2b (corrected) | prediction | verdict |
|---|---|---|---|---|
| held-out bpb (x2, equal) | 1.3348 | 1.3418 | within +0.05 of 1.3337 | pass |
| ask, app system turn (primary) | 0 / 0 | 12/20, clear 4/5 | >= 5 and clear <= 1 | **fail** (over-asks) |
| ask, no system turn (side) | 0 / 0 | 18/20, clear 0/5 | same | pass |
| toolgate used / max per message | 47 / 1 | 23 / 1 | >= 40 / <= 8 | used miss, max pass |
| phonegate (64) | 5 | 0 | >= 20 | miss |
GGUF sha 4666d441654265be; base byte-equal after. Replies take the trained form ("Your question can mean different things.
Which one do you mean?") but the options are mostly wrong or repeated; clear questions get broken tool calls. Reading:
asking is learnable in 600 frozen-base updates once the data is readable, but 86% ask rows (18,996 of 21,996), all under
the app system turn and with no "clear question, just answer" rows, teach "ask" as the default and push out tool use.
S2 (garbled) stays the Metis 2 checkpoint on tool use; S2b is kept as an arm. Next: S2c with ask rows at ~20%, matched
"clear -> answer or call" rows under the same system turn, and the scorer extended to judge option relevance.
