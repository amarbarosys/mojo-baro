# Lane ablate report

Branch `ablate` at 006fbb7, merge base 16fea23. Steering, ablation, layer dump and steer lens for the mojo-neuron explorer.

## Receipts
- `./run-tests.sh` (RUN_ALL=1, gpu-wait, lane tree, pack = main checkout e11b-qwythos-pack (absolute path in the receipt log), STATE_ENGINE .work/preflight/engine-dense): rc=0, PASS run-tests, FAIL: 0. Log `exchange/receipts/ablate/run-tests.log.txt`.
  - SKIP test_kq_prefill_gemm: no kq pack on this machine (ornith-stint/pack-kq); the lane does not touch that path.
- `bench/preflight.sh`: PASS on the tree after merging main (5584029), BARO_WIRE_PACK = main's ailab/pack-kq.
- `tools/ci-checks.sh`: green inside preflight.

## Wavewait
- wavewait: `bench/ww.sh mega_token` (BARO_MEGA=1 BARO_SPEC=0; the symbol is mangled `mega_token_SIMD_...`, so the full name matched nothing): PASS, barrier 10.8 %, vmem load 2.0 %, spill 0.1 %; receipt `exchange/receipts/ablate/ww/ww.json`; steering is off (sv_on=0), so the capture shows the added branch costs nothing when unused.

## Merge-readiness fixes (boss, 2026-11-09)
- uregex + serve/tokenizer.mojo taken from main (sync commit 08c28f8).
- kernel census scans serve/window.mojo (false orphan amar_rows_add_vec).
- benches pass steering off to mega_token_q4_k (new sv, sv_on args).
- 8 BARO_* variables documented in docs/settings-template.toml.
- docs/rules.md: 9 rules from this merge and the ledger.

## Gates that switch a feature off
None: steering paths are off by default (BARO_STEER unset, BARO_STEER_SERVE=0); the GPU steer checks ran in the mojo-neuron lane (mojo-neuron report-engine.md, lane-engine branch).
