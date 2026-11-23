# Metis model soup of tonight's arms (prereg, 2026-11-23)

Every arm tonight sits inside the 2-item seed band (test 43-45). All ten are fine-tunes of r2x0 with merged rank-64
experts: r2-n2.s1, n3.s1, n4.s1, starr, starc, starallr, starallc, s12, l2 (s1), n2s.s2. A uniform weight average
(model soup) of fine-tunes from one start often keeps the shared gain and cancels seed noise. Untried on Metis.

Arm SOUP = elementwise mean of the ten params.f32. Gates as every r2 arm.
Frozen: prediction test >= 46/48 (beyond night 2 + noise band edge) and all >= 58/64. Guard toolgate >= 52, bpb within
+0.5% of r2x0. Verdict: adopt if test >= 46; null if 43-45; harms if < 43.

## Result: soup 57/64, test 43/48, toolgate 53, bpb 1.23384. Verdict **null** (43-45 band); prediction >= 46 missed.
