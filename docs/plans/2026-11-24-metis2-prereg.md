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
