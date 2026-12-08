# Metis self-STaR: rationalized failure dreams (prereg, 2026-11-23)

Night 2 (`.work/r2/pool/n2`, writer and sampler = r2x0) left 134 of 1488 dream episodes failed (calc 37, note_save 42,
web_search 33, skill_read 18, memory_add 4). Plain sleep trains only on the 1354 kept ones, so the failures teach nothing.
STaR rationalization: re-run each failed task with the right tool named in the system turn ("Hint: the right tool is X."),
remove the hint from the rendered text, and keep the episode only when the phonegate checker passes it. Metis writes its
own reasoning toward the answer; no other model is involved.

Arms (start = r2x0 params, A8 expert recipe, seed 1, 600 updates, same as night 2):
- **R** (rationalized): n2 kept + hinted retries of the 134 failed tasks (K 4, seeds new), kept by the checker.
- **C** (retry control, same extra compute): n2 kept + unhinted retries of the same 134 tasks (K 4, same seeds as R).
- Extra rows equalized: both arms take min(kept R, kept C) extra rows, seeded draw, so dream count matches.
- Reference: night 2 itself (`r2-n2.s1`: test 45/48, toolgate 53, all 57/64).

Frozen before the run:
- H: hinted rationales unlock the failed kinds; R beats C on phonegate.
- Prediction: R test >= 46/48 and R all > C all; C equals night 2 within 1 (45 +- 1).
- Guard: toolgate >= 52 for both; test bpb within +0.5% of r2x0 (1.23380).
- Exercised check: hinted keep rate must exceed unhinted keep rate on the 134 tasks, else R is NOT EXERCISED (the hint did
  nothing) and the arm verdict is void.
- Hint-leak check: no kept R text contains "Hint:" (grep count must be 0).
- Verdict: works (R > C on test or all, guard met), null (R = C within 1), harms (R < C by 2+ or guard broken).

## Round 2: pooled failures (TAG=starall, POOLS="n2 n3 n4"), frozen before round 1 numbers
Same arms R / C, but base = kept episodes of nights 2-4 pooled, retries = failed tasks of all three nights (sampler r2x0).
Start r2x0, seed 1, 600 updates. Prediction: R test >= 46/48 and R all > C all; guard and checks as round 1.
## Result round 1 (2026-11-23, gpu-wait, `.work/r2/star.txt`)
| arm | phonegate all | test /48 | toolgate /56 | bpb |
|---|---|---|---|---|
| night 2 (ref) | 57/64 | 45 | 53 | 1.23391 |
| R hinted | 55/64 | 43 | 53 | 1.23391 |
| C unhinted | 55/64 | 43 | 52 | 1.23391 |

Retries: 70 distinct failed tasks x 4; kept hinted 191, unhinted 174 (exercised, margin 17); hint leak 0; extra rows 174 each.
Verdict: **null** (R = C on test and all; prediction R >= 46 missed; C missed 45 +- 1). Both arms lost 2 test items
to night 2, so the 174 retry rows themselves, hinted or not, cost about 2 items at this seed (seed noise on X0 was 1).
The hint changes what is kept by 17 episodes of 280, too few to move a 1528-row corpus. App/appx gates did not run
(appcheck `/dev/fd/3` under gpu-wait), same as the nights rows; phonegate and toolgate are the gate.
## Result round 2 (pooled n2-n4, `.work/r2/starall.txt`)
| arm | phonegate all | test /48 | toolgate /56 | bpb |
|---|---|---|---|---|
| R hinted | 56/64 | 43 | 54 | 1.23387 |
| C unhinted | 58/64 | 44 | 52 | 1.23388 |

133 failed tasks x 4: kept hinted 321, unhinted 328. **R NOT EXERCISED** (hint did not raise the keep rate), verdict void.
Across both rounds the tool hint in the system turn does not steer the 73M model: it keeps at the unhinted rate.
Self-STaR by system-turn hint is closed for Metis at this size; a hint the model can follow (forced first tool-call
token, prefix-forced `<tool_call>{"name": "X"`) is the variant left open.
