# Plan: Metis sleep round 2, neuron surgery + dream manipulation, target phone tools (2026-11-22)

Mario 2026-11-22: card free; put Metis to sleep, try neuron surgeries and dream manipulations. Choices: target = phone
tools (now / phone / notes / memory / web_search in the app tool set); surgery arms = ablate failure units, grow fresh
units, two-position implant; dream arms = failure replay, counterfactual edits, nightmares (unlikelihood), shuffled-label
control. Start: A8 s1 (params c4f37558, `.work/sleep/arm-A8-p1-1/m/params.f32` or `~/Models/metis/metis-73m-p1a8/`).

## Why a new eval first
A8 on the app check in the app tool set (appx, 8 SweepTest cases): finals 7 / 7 / 6. Eight cases cannot separate eight arms
(one item = 12.5 pp). Flip4 test (Brain 2026-11-22-metis-a8-flip4): with the old 4-tool system prompt Metis answered
from memory. So step 0 builds a held-out phone eval large enough to read a 3-item difference.

## Steps (each commits; GPU via gpu-wait, 16K floor, 3 seeds per arm)
0. Eval `phonegate`: 64 questions over the app tools, phrasings written by hand (not apptoolgen templates), split
   dev 16 / test 48 by family; real tool results as the appcheck TOOLSET=app replica; score = called right tool, valid,
   final uses the result (toolgate scorer). Baseline A8 s1-s3 and P1, twice (same-arm noise floor). Bars frozen from it.
1. Control C0: A8-style expert sleep (frozen base, rank-64 expert, KL 1/3, lr 1e-4, 600 updates) on wake episodes of
   the phonegate dev families + apptoolgen rows, plain dreams (metis-sleep-round a2 path).
2. Dream arms (same dream count, same checker, same updates as C0):
   D1 failure replay (dreams weighted by wake fail rate per family); D2 counterfactual edits (kept dreams with changed
   values, truth recomputed by the real tool); D3 nightmares (runaway / wrong-tool dreams as unlikelihood negatives);
   D4 shuffled-label control (answers shuffled across items, must lose to C0);
   D5 SkillOpt dream writer (Mario 2026-11-22): skillopt-train tunes the dream writer's prompt (target_backend
   openai_compatible -> Metis /v1), objective = kept-dream rate x distinct 3-gram ratio on dev families only.
   Twin sharing (Mario 2026-11-22, both options):
   T1 one shared pool: one writer per round, the checked pool feeds C0 and D1-D5 (only the manipulation differs);
   X1 cross-dream: two twins on different seeds write in one spark process (engine 0/1, temperature > 0), each trains
   on the union; control X0 = same dream count from its own writer only. Falsifier: the twins' sets must differ
   (distinct 3-gram ratio, amendment-1 rule) or X1 is NOT EXERCISED.
   Speed: 2 gpu-wait training jobs at once (cap 2), gates on CPU (GATE_MODE=toolgate-cpu) while the GPU trains.
3. Surgery arms (on C0's data):
   S1 ablate failure units (FFN units by fire-rate difference failed vs passed wake episodes, top-k zeroed before sleep,
   k from a 3-point sweep on dev); S2 grow fresh units (zero-init FFN width, function-preserving, only new units train);
   S3 two-position implant (implant keys round 2 on the mojo-neuron CPU replica first, keys-only, then into sleep).
4. Gates per arm: phonegate test 48, toolgate 56, dev 16, appx 8, bpb (must stay within +0.5% of A8).

## Prereg (frozen before step 1 numbers)
Bars and predictions per arm go in `docs/plans/2026-11-22-metis-sleep-surgery-prereg.md` after step 0's noise floor.
