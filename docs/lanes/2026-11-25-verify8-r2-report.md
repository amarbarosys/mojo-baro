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

### K0 result (`exchange/receipts/verify8-r2/k0-rows-m8.log`, tree 07944fd, one gpu-wait job, pack = TurboFCFusion q4)

us per call, median of 3 repeat medians; GB/s = 50,135,040 B / time.

| arm, m = 8 | gate us | gate GB/s | down us | down GB/s |
|---|---|---|---|---|
| turbo m = 1 (base) | 63.1 | 795 | 65.2 | 769 |
| bf16 WMMA D=4 (today's opt-in 8-row route) | 119.0 | 421 | 127.7 | 392 |
| int8 WMMA incl. quantize (not wired) | 94.6 | 530 | 113.9 | 440 |
| dot2 rows MR 8 U 2 | 202.8 | 247 | 212.0 | 236 |
| dot2 rows MR 8 U 1 | 155.6 | 322 | 159.0 | 315 |
| exact turbo rows MR 8 | 189.0 | 265 | 183.7 | 273 |
| q4rowb MR 8 (default build's 8-row route) | 209.9 | 239 | 217.0 | 231 |

| id | verdict |
|---|---|
| K0.1 | FAIL: dot2 m=8 is 1.70x / 1.66x the WMMA route. The row kernels are instruction-bound in m (16 dot2 per row per block); closed for m > 4 |
| K0.2 | FAIL as predicted (and worse than the estimate: 203 us, not 80 to 95) |
| K0.3 | not evaluated: MR 3..6 lines are in the receipt, the m=8 point already decides |
| K0.4 | PASS: exact turbo MR 8 189 / 184 us |
| K0.5 | PASS: max rel 3.8e-4 gate, 1.8e-3 down (bar 2e-3) |

Reading: only a WMMA keeps the instruction count flat in m. The route to 750 GB/s is fewer VALU per weight in the WMMA
kernel (today about 125 VALU and 4 WMMA per 512 weights), not a row kernel.

## K1: `amar_fewrow_nib`, bit-built bf16(128 + n) fragments in the WMMA geometry

Change (`kernels/fewrow.mojo`): weights enter the WMMA as bf16(128 + n) = `0x4300 | n` built with dword bit ops (the dot2
trick), in pair order; `amar_fw_prep` writes A once per GEMM in the same order plus the per-block row sums, so the two
ones-WMMAs per block go away (`d * (dot - 136 * sum)`); m <= 8 keeps 4 accumulator registers. ISA receipt D=4: 123 VGPR at
D=2, 0 spills; the compiler narrows the dword ops to 16-bit ops (`v_or_b16`, `v_and_b16`), about 87 VALU per block where
44 were intended.

### Predictions (frozen by this commit, before the run)

| id | claim | pass if |
|---|---|---|
| K1.1 | fewer VALU and 2 of 4 WMMAs gone give a modest gain | NIB D=4 incl. prep <= 0.95 x WMMA D=4, both shapes |
| K1.2 | it does not reach the int8 route | NIB D=4 incl. prep >= IU8 on the gate shape |
| K1.3 | the prep launch is small | NIB - NIBNOPREP <= 8 us, both shapes |
| K1.4 | numerics in the dot2 class | host check vs fp64 max rel <= 2e-3 at m = 8 and m = 5 |

## K2: `amar_fewrow_iu4`, the q4 nibbles enter `v_wmma_i32_16x16x16_iu4` with no unpack

Idea: Q4_0 stores a block as 16 bytes of two nibbles; the iu4 WMMA takes 16 unsigned nibbles per lane in 2 VGPRs. The
16 loaded bytes are two B operands as they are: zero VALU to unpack. Activations become P signed 4-bit planes per 32-block
(`amar_fw_prep4`: per-block scale max/(2^(4P-1) - 1), nibbles in the Q4_0 byte order, block sum folded into
`-8 * scale * sum(q)`), one WMMA pair per plane, planes chained through the C operand with a 4-bit shift. Integer exact
for the quantized activations; the only error is the activation rounding (P = 2: int8, the IU8 class; P = 3: 12 bits;
P = 4: 16 bits). ISA receipt (`tools/isa-receipt.py .work/v8r2/bench-iu4`, D = 4): 88 to 90 VGPR, 0 spills; per block
2P WMMA, 4(P-1) shifts, 4 cvt, 8 fma. The bf16 route has about 125 VALU and 4 WMMA per block.

### Predictions (frozen by this commit, before the run)

| id | claim | pass if |
|---|---|---|
| K2.1 | P = 2 beats the int8 route | IU4 P2 incl. prep <= 0.92 x IU8, both shapes |
| K2.2 | P = 3 incl. prep beats the bf16 WMMA route by 25% | <= 0.75 x WMMA D=4, both shapes |
| K2.3 | P = 3 on a prepared A reaches 600 GB/s | <= 83.5 us, both shapes; 750 GB/s (66.8 us) predicted NOT met |
| K2.4 | error falls 16x per plane | max abs err / max abs ref: P2 <= 5e-3, P3 <= 4e-4, P4 <= 4e-5 |
| K2.5 | each extra plane costs under 8 us | P4 - P3 and P3 - P2 <= 8 us (prepared A) |
