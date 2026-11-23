# Metis overnight report (2026-11-23 night)

Best Metis so far: **night 2** (`.work/sleep/r2-n2.s1`, phonegate test 45/48, all 57/64, toolgate 53). Nothing tonight beat it yet.
All numbers are real runs (P31: real), seed 1 unless noted, gates = phonegate + toolgate (app/appx gates fail with
`/dev/fd/3` under gpu-wait; open item).

## Rounds
| round | prereg | arms | test /48 | verdict |
|---|---|---|---|---|
| self-STaR r1 (night-2 failures, hint in system turn) | `docs/plans/2026-11-23-metis-self-star-prereg.md` | R 43, C 43 | 43 / 43 | null; retry rows cost 2 items |
| self-STaR r2 (pooled n2-n4 failures) | same | R 43, C 44 | 43 / 44 | NOT EXERCISED: hint kept 321 vs 328 |
| recipe sweep (1200 updates, lr 2e-4, seed 2) | `docs/plans/2026-11-23-metis-sleep-sweep-prereg.md` | S12 44, L2 45, seed-2 control 43 | 43-45 | null; seed noise floor = 2 items |
| model soup of 10 r2x0 fine-tunes | `docs/plans/2026-11-23-metis-soup-prereg.md` | soup 43 | 43 | null |

## Where Metis fails (test misses over 12 arms; diagnosis only, not a training target: it is the test set)
| item | arms failing | what Metis does (night 2) |
|---|---|---|
| google kotlin channels for me | 12/12 | note_save("work", "channels"): "google" is not read as search |
| please remember I am allergic to peanuts | 9/12 | note_save("todo", "plants.webp"): memory_add not chosen, args invented |
| what is 81 squared | 7/12 | calc("81*2"): "squared" read as x2 |
| remember that I parked near gate b | 6/12 | now(): wrong tool |
| what does your research skill say | 5/12 | skill_read misses |
| multiply 64 by 64 / 7 to the power of 3 | 5 / 3 | calc expression errors |
Three gaps hold every miss: verb-to-tool mapping (google, remember), memory_add vs note_save, and math words (squared,
power). Nights and dreams do not close them because the dream writer rarely writes these phrasings. The fix must be
chosen from dev or dream-pool failures (n2 pool fails: calc 37, note_save 42, web_search 33, skill_read 18, the same
kinds), never from these test items.

## What we learned
- A tool hint in the system turn does not steer 73M Metis: hinted retries pass at the unhinted rate. The open variant is a
  prefix-forced hint (the tool name forced as the first tool-call tokens).
- More checker-passed rows from failed kinds do not help; 174 extra rows cost 2 test items.

## Not done (needs code, chosen against tonight)
- D3 nightmares: the trainer has no unlikelihood loss (change in `run.mojo`).
- Faster: the spark megakernel (`BARO_SP_MEGA=1`, 2,633 vs 1,766 tok/s) covers greedy one-shot runs only; serve mode and
  sampling still use launch kernels.
