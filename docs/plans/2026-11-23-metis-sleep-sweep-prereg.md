# Metis sleep recipe sweep on the night-2 corpus (prereg, 2026-11-23)

Night 2 (start r2x0, corpus `.work/r2/pool/n2/d.u16`, 600 updates, lr 1e-4, seed 1) = test 45/48, all 57/64, toolgate 53.
The recipe (600 updates, lr 1e-4) was never swept on dream corpora. Self-STaR rows cost 2 items, so data volume is not the lever.

Arms (start r2x0, n2 corpus, A8 expert recipe otherwise unchanged):
- **S12**: 1200 updates, lr 1e-4, seed 1.
- **L2**: 600 updates, lr 2e-4, seed 1.
- **N2s2**: night 2 recipe, seed 2 (noise floor for the two above).

Frozen: H = the recipe is under-trained on dreams. Prediction: S12 or L2 test >= 46/48. Guard: toolgate >= 52,
bpb within +0.5% of r2x0 (1.23380). A gain counts only if larger than |N2s2 - night 2| on test.
Verdict: adopt the best arm by test then all, if it beats night 2 beyond the noise floor.
## Result (2026-11-23, `.work/r2/sweep.txt`)
| arm | phonegate all | test /48 | gates |
|---|---|---|---|
| night 2 (s1, ref) | 57/64 | 45 | tool 53 |
| S12 1200 updates | 58/64 | 44 | see below |
| L2 lr 2e-4 | 58/64 | 45 | |
| N2s2 night-2 recipe, seed 2 | 56/64 | 43 | |

Gates: s12 s1 bpb 1.23395 tool 52; l2 s1 bpb 1.23419 tool 53; n2s s2 bpb 1.23377 tool 53.
Noise floor |N2s2 - night 2| = 2 test items. No arm beats night 2 beyond it. Verdict: **null**; the recipe is not the
lever. Every arm tonight (43-45) sits inside the 2-item seed band, so self-STaR and the sweep cannot be told apart from seed.
Next lever: new task kinds the checker grades (multi-tool chains), not recipe or volume.
