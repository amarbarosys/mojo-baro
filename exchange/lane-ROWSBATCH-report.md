# Lane rowsbatch report (2026-12-01)

Goal: multi-session (BARO_SEQS > 2) decode throughput for babel-net translation batches (owner: every local model on mojo-baro).

## Changes
- `serve/rows.mojo`: row wrappers (embed, rope q/k, KV append, attention short + split with each row's own dns, conv + gates,
  delta, argmax, token gather); row = block_idx.z, per-row int64 descriptor; they call the unchanged kernel functions.
  `BARO_ROWS_BATCH` (default 1, 0 = per-row launches). `BARO_ROWS_WMMA_MIN` (default 0 = off) routes rows GEMMs through
  `prefill_rows.kq_gemm_lds`.
- `docs/settings*.toml`, `docs/OPERATE-AUDIT.md`: the two env names plus the fusion request fields (`sampling.fuse_*`) that
  were already undocumented on main (settings-check failed there).

## Receipts (babel-net 20 docs ro -> 5 langs, Ornith-1.5-9B kq pack, 32 sessions, exclusive card, `scripts/baro_ab.sh`)
| arms | decode ms/step | docs differing vs arm 0 |
|---|---|---|
| BARO_CKPT=0: per-row / per-row again / batch / batch+WMMA | 158.6 / 157.9 / 143.4 / 155.1 | - / 2 / 2 / 11 |
| checkpoints on: per-row / per-row again / batch+WMMA | 158.0 / 159.9 / 146.7 | - / 3 / 11 |
Batch keeps identity at the A/A noise level (multi-session output already varies run to run, not from prefix checkpoints).
WMMA: no gain, more divergence -> off. Engine rocprofv3 (via an --engine wrapper; baro-serve strips the engine env): GPU busy
79.3 of ~85 s, K-quant GEMMs dominate, few-row decode GEMMs 3-5x off weight bandwidth -> next lane: few-row K-quant decode GEMM.

## Gates
- `tools/ci-checks.sh`: all non-GPU checks passed. `bench/preflight.sh`: PASS 779c2250843c.
- `run-tests.sh` receipt: exit code 1, 64 PASS, 1 failing gate (`ckpt-s4`, 2 FAIL lines: the gate and its detail); the state
  gates after `ckpt-s4` did not run. Log `.work/run-tests.log` in the lane.
- Gate coverage: the A/B arms ran with prefix checkpoints both off (BARO_CKPT=0) and on (second table row, default settings).
- `run-tests.sh` (STATE_ENGINE = lane preflight engine-dense): all gates up to `ckpt-s4`, which FAILs
  "3 create identity.weights_uuid is non-null"; the same gate FAILs identically on main's engine (`.work/engine-main-check`,
  `.work/ckpt-s4-main.log` in the primary checkout): pre-existing, not this lane.
- ISA receipt: row wrappers 4-164 VGPR, no spills, no private segment.
