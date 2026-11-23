# Metis consecutive sleep nights (prereg, 2026-11-23)

Night 1 = r2x0 (`.work/sleep/r2-x0.s1`, phonegate test 45/48, toolgate 54). Nights 2, 3, 4: each night's model writes
2 x 400 dreams (pool seeds 100K+1, 100K+2), answers them itself (TEMP 0.7, K 4), the phonegate checker keeps the right
ones, and the A8 expert recipe (frozen base, rank 64, KL 1/3, 600 updates, merge) trains from that night's start params.
One seed per night (seed noise across X0 seeds was 44 to 45 test). Driver: `miniagi/latent/metis-sleep-r2.sh night K`.

Frozen before the run:
- H: repeated nights keep or add phonegate test score (self-improvement compounds while the checker filters).
- Prediction: night 4 test >= 45/48; no night below 43/48 (r2x0 minus 2).
- Guard: toolgate must stay >= 52 (r2x0 54 minus 2); dev bpb drift reported.
- Collapse signal: kept-dream rate falls or dreams lose kind diversity night over night (pool check.txt).
- Verdict: compounds (night 4 > 45), holds (43..45), decays (any night < 43 or toolgate < 52).

## Result (2026-11-23, gpu-wait job mwsrkcivbmpp, `.work/r2/nights.txt`)
| night | phonegate all | test /48 | toolgate /56 | web dev used | test bpb | dreams kept |
|---|---|---|---|---|---|---|
| 1 (r2x0) | 57/64 | 45 | 54 | 1/3 | 1.23380 | (X0 pool) |
| 2 | 57/64 | 45 | 53 | 3/3 | 1.23391 | 1354/1488 |
| 3 | 59/64 | 45 | 54 | 3/3 | 1.23402 | 1306/1432 |
| 4 | 59/64 | 45 | 53 | 3/3 | 1.23416 | 1297/1356 |

Verdict: **holds** (test flat at 45, prediction ">= 45" met, no compounding; guard met, toolgate >= 53).
The dev gain (57 -> 59) and the web tool rows (1/3 -> 3/3 valid, used) moved; the held-out test did not, so the
gain is on the dev questions the D1-style kinds came from, not general. Pool size falls night over night
(1488 -> 1356 rows) while keep rate rises (91% -> 96%): dreams get easier and fewer, the first sign of narrowing.
bpb drifts up +0.00035 over 3 nights. Next lever is not more nights: new tasks the checker can grade (talk arm, D3).
