# turbo_rows round A: preregistration (2026-11-16)

Change: A rows to int8 + f32 scale per 32-block, sudot4 dot against Q4_0 nibbles, int8 LDS stage.
Two arms: QA-LDS (quantize while staging, per block) and QA-PRE (separate pre-kernel writes int8 A + scales).

Gate (fixed before any speed number):
1. Teacher-forced top-1 agreement >= 99% vs the shipped bf16 turbo_rows path over the stable prompt set,
   a same-arm repeat of the baseline beside it (27B near-tie flips p03/p08 class are read against that repeat).
2. Logit cosine >= 0.999 on spot checks.
3. Kernel test: max abs error vs an exact int8 reference of the same quantization = 0 (sudot4 integer path is exact).
Only an arm passing 1-3 gets a speed read: bench_turbo_rows m = 1, 2, 3 on gate and down shapes, cold cache,
against the shipped kernel (80.8 / 82.7 us at m = 3). Kill if m = 3 is not faster than shipped on both shapes.
