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
