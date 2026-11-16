# Speculation default: MTP k=7 on the FEWROW build vs today's k=2 (2026-11-16)

Candidate from the dflash2 lane D1 (same job): MTP k=7 on `-D BARO_FEWROW=1` 76.72 tok/s vs k=2 70.94; k=7 on the
default build 50.15. ids vs m=1 differed on 6/20 (k7 fw1) vs 2/20 (k2).

## Gate (frozen before the run): `bench/kdefault-gate.sh`, nerkyor 27B q4 pack, 20 mtp-prompts, GEN 256, TMAX 16384
- G1 (re-frozen before any measurement: BARO_FORCE refuses spec): prompts whose 256 greedy ids differ from the m=1
  launch-path reference, b <= max(a, a2) + 2; a2 (repeat of a) shows the run-to-run floor.
- G2: live median tok/s_gen b > a, same job.
Both pass -> FEWROW=1 becomes the build default and the nerkyor pack gets `spec-k.txt` = 7.

## Result (tree 2392665, `.work/kgate/run/summary.txt`): G1 FAIL, G2 PASS -> default NOT changed

| arm | ids != m=1 ref (of 20) | tok/s_gen median |
|---|---|---|
| a: FEWROW=0, k=2 (default) | 8 | 70.52 |
| a2: same, repeat | 8 | 70.60 |
| b: FEWROW=1, k=7 | 12 | 76.08 (1.079x) |

b is 7.9% faster but differs from the reference on 4 more prompts than the default (bar: at most 2 more). The
8-row WMMA verify route is not bit-exact (dflash2 D1 E2). It stays opt-in (`-D BARO_FEWROW=1`, `BARO_SPEC_K=7`).
Side finding: the default plain megakernel hit NOT-RESIDENT on request 1 of a resident run three times today
(fail word 1, invalid tokens); the gate's reference arm runs on the launch path for that reason.
