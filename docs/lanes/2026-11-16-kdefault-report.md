# Speculation default: MTP k=7 on the FEWROW build vs today's k=2 (2026-11-16)

Candidate from the dflash2 lane D1 (same job): MTP k=7 on `-D BARO_FEWROW=1` 76.72 tok/s vs k=2 70.94; k=7 on the
default build 50.15. ids vs m=1 differed on 6/20 (k7 fw1) vs 2/20 (k2).

## Gate (frozen before the run): `bench/kdefault-gate.sh`, nerkyor 27B q4 pack, 20 mtp-prompts, GEN 256, TMAX 16384
- G1 (re-frozen before any measurement: BARO_FORCE refuses spec): prompts whose 256 greedy ids differ from the m=1
  launch-path reference, b <= max(a, a2) + 2; a2 (repeat of a) shows the run-to-run floor.
- G2: live median tok/s_gen b > a, same job.
Both pass -> FEWROW=1 becomes the build default and the nerkyor pack gets `spec-k.txt` = 7.
