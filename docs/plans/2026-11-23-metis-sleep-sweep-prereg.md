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
