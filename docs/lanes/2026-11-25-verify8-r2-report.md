# verify8-r2: 27B q4 verify step at full bandwidth (2026-11-25)

Brief: `docs/lanes/2026-11-25-verify8-r2-brief.md`. Skills loaded: gpu-kernels, bench-gates, wavewait, mojo-baro, mojo-lean,
memory-optimization, mojo-nightly-lane-builder, lanes, ops.

## State found at lane start

- The nerkyor q4 pack and the DFlash2 draft pack are not on disk (they lived in the removed lane `nerkyor-vs-forge`); `/home`
  has 20.4 GB free, a rebuild takes about 17 GB. ASK sent to the boss. Until answered, kernel work uses the same-shape
  27B q4 pack on disk: `~/.cache/baro/qwen35-eec459db896e8bc6/packs/51077bf8...` (TurboFCFusion bake a4eb549, 506 q4
  tensors, H 5120, FFN 17408, 64 layers). Engine numbers on that pack are not nerkyor numbers and are labelled so.

## K0: row kernels at m up to 8 (kernel bench, before any kernel edit)

Question: `amar_turbo_rows_dot2` (LDS-staged A rows, v_dot2_f32_bf16) is wired for m = 2..4 only. Nobody timed it at
m = 5..8. It reads each weight block once per wave and its m = 3 cost is 65.9 us on the gate shape, so it may already
beat the WMMA route (118.9 us) at m = 8 with no new kernel.

Bench: `bench/bench_turbo_rows.mojo -D VERIFY8=2`, real blk.0..7 FFN weights rotated (400 MB per shape), 8 launches per
sync, 11 batches, 3 repeats, 1 s warm work first. ISA receipt of the build (`tools/isa-receipt.py`): dot2 MR 8 U 2
77 VGPR, 0 spills; exact turbo MR 8 131 VGPR, 0 spills.

### Predictions (frozen by this commit, before the run)

| id | claim | pass if |
|---|---|---|
| K0.1 | dot2 at m = 8 beats the bf16 WMMA route | DOT2 MR 8 U 2 <= 0.80 x WMMA D=4 m=8, both shapes |
| K0.2 | dot2 at m = 8 stays under the 750 GB/s line's cost | gate <= 66.8 us, down <= 66.8 us: predicted FAIL (estimate 80 to 95 us, VALU-bound: 256 dot2 per wave per chunk) |
| K0.3 | dot2 row cost is linear | (m=8 - m=3) / 5 within 2 to 6 us per row on the gate shape |
| K0.4 | exact turbo at m = 8 loses to WMMA | TURBO MR 8 >= WMMA m=8 (about 8 VALU per weight per row) |
| K0.5 | dot2 output at m = 8 is within the dot2 m = 3 error class | host check vs fp64 max rel <= 2e-3 |
