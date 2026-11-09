# Lane NEURON2 report (baro `neuron2`, mojo-neuron v2 engine ops), 2026-11-09

Branch `neuron2`, four commits on `db33df7`: 69aec4f `BARO_CAPTURE` (A1), 40f9226 neuron gain and target dNLL in the steer lens (A2, A3), 7c37795 baro-serve `steer`/`capture` passthrough (E1), 7ce6c1f rank-k implants `BARO_IMPLANTS` (G1).
All four are host-side hooks in the layer loop, the harness and the Rust server; none changes a kernel (`git diff db33df7..neuron2 -- kernels` is empty), so no wavewait receipt applies. Features cost nothing unless their env or request key is set:
capture and implants disable batched prefill, speculation and the megakernel for the process; a request with `gain` runs the layer loop.

Receipts:
- run-tests: `./run-tests.sh` with `BARO_PACK=.work/e11b-qwythos-pack STATE_ENGINE=.work/engine-9b-imp` on the neuron2 tree at 7ce6c1f: `PASS run-tests: all tests` and `rc=0`, log `/home/mario/Projects/mojo/mojo-baro-lanes/neuron2/.work/run-tests.log` (167 kernels, 71 in registry, 0 orphans; state gates and latentos-check green).
- A1: mojo-neuron `scripts/capture-check.sh`, layers 0, 16, 31 residual bit-equal to `BARO_DUMP` (lane-causal 84d53ff).
- A2/A3: `scripts/scan-check.sh` (A2b PASS), `scripts/surgery-check.sh` PASS: engine gain 0 equals the surgery-baked pack's logits, max diff 0.000.
- E1: `scripts/e1-check.sh` PASS: HTTP steered logits equal the direct engine gain run (0.000); capture records byte-equal.
- G1: `scripts/implants-check.sh` PASS: k=0 and `"implants":0` bit-equal to the unmodified engine; keyed prompt moves 4.3 logits, unrelated prompt 0.
Gate scripts and reports live in mojo-neuron `lane-causal` (`docs/reports/2026-11-09-causal.md`), receipts under that worktree's `.work/`: `/home/mario/Projects/mojo/mojo-neuron-lanes/causal/.work/scan-check`, `.../surgery-check`, `.../e1-check`, `.../implants-check`, `.../capture-check`.

Not in this branch (on `neuron2b`): `slens_foil` (A2c-group, verdict MISSED), the splice op (its pre-registered NLL bars FAILED; the KL bars that pass were written after seeing run 1, so that pass is POST HOC) and the A5 routing-weight plane (gate not run, PARKED: no RegesCore pack on this machine and a 35B pack rebuild needs Mario).
`lane-merge neuron2` is run by the boss from the baro main checkout. Its first run was NOT READY for: this report not on the branch, five undocumented BARO_* knobs (docs/settings-template.toml, fixed), and the bench builds step (all 45 benches wrote the same `-o .work/ci-bench-bin` under build-many's parallel jobs, so cached copies raced; tools/ci-checks.sh now gives each bench its own output name).
