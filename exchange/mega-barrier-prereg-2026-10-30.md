# Prereg: kq megakernel, z projection moved into the delta phase (2026-10-30)

Frozen before the 20-prompt A/B.

## Cause (receipt: wavewait on `.work/kq/att11/run` dispatch 4127, engine-mega11)

`s_barrier` 0x4e02c is the trailing `barrier()` of the grid barrier after the ssm delta scan (pbase+5). The traced
SIMD holds waves of two blocks with `bid >= NH_V`: no pc of `delta_col` (0x4939c..0x4dba4) ran on it, wave 0 spins
in the grid barrier (0x4dda8 / 0x4debc, 5.8K polls) and the other waves wait at 0x4e02c (36.3K cycles per wave per
layer, max 74K). The delta scan runs on 32 of 96 blocks and 4 of 8 waves each; 64 blocks have no work in that phase.

## Change

KQ instance only: `BARO_MEGA_ZD` z groups (default all 512) leave the fused qkv/z/a/b loop and run in the delta
phase on blocks `bid >= NH_V` (z is read first by the out-norm phase). Per-row arithmetic unchanged (`kq_row2` /
`kq_row1`), so ids must equal. q8 / q4 code objects must stay byte-equal.

## Predictions

- ids: candidate == control on 20/20, `bench/mega-kq-check.sh` PASS 20/20.
- p01 stamps: ssm qkv+z (1>2) falls by the z share (~25%); delta (4>5) rises by at most the same amount.
- 20-prompt median tok/s, same job: candidate > control on both toolchains (1.2 main and 1.1 at c12f003); predicted
  +1 to +3%.
- No minimum-gain bar: a faster median with equal ids lands.
