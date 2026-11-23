# Metis tokenizer v4 (prereg, 2026-11-23)

Goal (Mario): more bytes per id AND a smarter Metis, judged without a full retrain.
x4096 now: V 8192, superbpe stage 2 from 4096 ids, 3.48 bytes per id on the training corpus. A held-out app tool call
(memory_add, 93 bytes) costs 21 ids: the JSON scaffolding is already one id each, but `memory_add` is 5 ids
(m|em|ory|_|add) and plain words split badly (pe|an|ut|s): the app tool rows are not in the tokenizer sample and stage 1
stops at 4096 ids.

## Stage A (CPU, `miniagi/latent/tok4.sh .work/tok4`)
Arms at V 8192, same sample recipe as x4096 (qwen2 stage 1, 70% wiki, 600 MB, tpl dedupe):
x4 = X2T 4096 (x4096 recipe, control) · x6 = X2T 6144 · x4a = x4 + app rows source · x6a = x6 + app rows source.
Scores: bytes per id on every held-out tail (wiki, brain, tx, mm, gsmt, tools, code, papers, bench, graphs, app) and ids
per held-out app tool call.
Frozen predictions: x6a vs x4: ids per call -15% or better; app bytes per id +10%; wiki bytes per id within -2%;
bench (LAMBADA/ARC/PIQA text) bytes per id within -2%. Pick for stage B = best ids per call among arms whose wiki and
bench stay within -2% of x4.

## Stage B (GPU, cheap quality check, no full retrain)
Two arms, equal BYTES seen, from scratch, 73M, 1,500 updates, 2 seeds each, interleaved: x4 vs the stage-A pick.
Score: test bpb (tokenizer-independent) on the same held-out bytes. Falsifier: pick bpb worse than x4 beyond the seed
spread -> stop, x4096 stays. Pass -> stage C.

## Stage C (GPU, real model)
Transplant: current Metis (night 2) re-tokenized to the pick, new ids initialised as the mean of their x4096 piece
embeddings, 600-update continue on the r2 mix; phonegate test, toolgate, bpb against night 2.

## Stage A result (2026-11-23, `.work/tok4/table.tsv`, bpeq rebuilt from source: the `.work/bpeq` copy was stale)
| arm | wiki | bench | app | tools | code | ids per call |
|---|---|---|---|---|---|---|
| x4 (control) | 4.034 | 3.714 | 4.180 | 4.440 | 2.503 | 14.58 |
| x6 | 4.032 | 3.712 | 4.211 | 4.424 | 2.496 | 15.08 |
| x4a | 4.035 | 3.715 | 4.179 | 4.436 | 2.503 | 14.58 |
| x6a | 4.034 | 3.710 | 4.211 | 4.418 | 2.496 | 15.08 |

Verdict: **null**. Every arm within 1% of x4 on every source; ids per call -15% predicted, got 0% (x4a) and +3% (x6a).
The app source is 2.4 MB of a 600 MB sample (0.4%): too small to earn merges. X2T 6144 trades call ids for app prose.
Stage B not run (no candidate). Finding for the coder goal: code is the worst source at 2.50 bytes per id
(wiki 4.03); a code-weighted sample is the tok4 lever left, judged after the code data is chosen.
