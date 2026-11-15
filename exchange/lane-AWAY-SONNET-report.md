# Lane away-sonnet report (2026-11-15)

Branch `lane-away-sonnet`, 17 commits on main 3ba6c8b. Full detail: `docs/lanes/2026-11-15-away-sonnet-report.md`.

## Gates

- `bench/preflight.sh`: PASS, stamp e8d45903e00b (ci-checks, rdna4-probe, 39 builds, baro-serve), tree clean at the stamp.
- `./run-tests.sh` under gpu-wait on the lane worktree: `PASS run-tests: all tests, pack .work/engine-pack-q4`, rc=0, exit 0. Receipt:
  `exchange/receipts/away-sonnet/run-tests-final.txt`. The run passed 24 tests from the sha-keyed pass cache and ran the rest.
- `tools/ci-checks.sh`: all non-GPU checks passed (it failed 5 checks mid-lane, fixed in c29eed0).
- Cargo: 145 + 24 tests pass (`serve/`).
- Kernels changed: none. `kernels/test_warp_sum_order.mojo` is a new test file; the one engine change is a test-only env knob
  (`BARO_TEST_FAILWORD=1`, host side, off by default).

## What landed

- Job 1, FSM rows run live with three arms (pre-fix eb35717, candidate, control): B-M1 fail word to HTTP 502, B-M7 mid-decode KV
  exhaustion, B-M13 `captured`, C6 `grejected` wire word, C15 shim check on the card, A-M13 text between tool calls (Rust fix).
  B-M4 and B-M2 NOT TESTABLE as symptoms; B-M10 and spark B-M14 NOT EXERCISED, reasons in the docs.
- Job 2: Qwen2.5-0.5B reads min 92.2 / mean 97.9 forced agreement (BASELINE row said 68.8 / 85.0); no divergent layer;
  `tools/layer-compare-oracle.py`.
- Job 3: BLOCK (work gate wants `mojo-port verify`, repo tool has no iTools folder; boss: no escape). Oracle test mode and fixture committed.
- Job 4: `warp.sum` on gfx1100 equals the xor 1,2,4,8,16 tree bit for bit, 4096 waves, in `run-tests.sh`.
- Harness fix: `tools/build-many.sh` replaces the destination when restoring a cached binary (a stale 644 file made run-tests exit 126).

## Merge notes

Not merged by this lane. main moved to c88196d (other lanes) while this lane ran: the trial merge in `lane-merge` is the check.
Receipts are under `exchange/receipts/away-sonnet/`.
