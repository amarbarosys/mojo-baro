# Report: DFlash2 speculative decoding (lane-dflash2, 2026-11-16)

Brief: `docs/lanes/2026-11-16-dflash2-brief.md`. Skills loaded: qwen38-nerkyor-coder, gpu-kernels, inference-kernels,
kernel-parity, bench-gates, mojo-lean, mojo-nightly-lane-builder, memory-optimization, rdna3-isa, lanes.

## Flag: the verify window is 8 rows, not 9

llama.cpp `common/speculative.cpp:1100-1102`: "DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising
yields at most block_size-1 draft tokens". The checkpoint has `dflash_config.block_size = 8`
(`~/Models/qwen38-27b-nerkyor-coder-q4lynn/dflash2-fp8/config.json`), so a DFlash2 cycle drafts 7 tokens and the target
verifies anchor + 7 = **8 rows**. That fits `SM = 8` / `MROWS = 8` as they are: no scoped verify capacity is needed.
SLOTS >= k + 2 = 9 (`serve/engine.mojo:1819`), which is the registry default `KMAX + 1`. The brief's `T_verify9` is
`T_verify8` below.

## D1: 8-row verify window at 27B shapes (falsifier)

Target: nerkyor Q4LynnStyle-Q8MTP requantized to the q4 pack (`../nerkyor-vs-forge/.work/nerkyor/pack-q4`, 505 q4
tensors, pack_sha256 `9485055a...`). The 8-row window runs today as an MTP k=7 window: same trunk, same accept and
ring rollback, a different drafter.

Change: `serve/window.mojo::gemm_w` sends Q4 GEMMs with m > 4 to `amar_fewrow_wmma` D=4 when `-D BARO_FEWROW=1`
(default 0, so no default path changes; m <= 4 stays on turbo). D=4 fits every 27B Q4 shape (K/32 = 160, 192, 544 are
multiples of 32); D=8 fits none. Bench: `bench/bench_turbo_rows.mojo` gains a D=4 arm set for shapes that fail D=8.
Harness: `bench/dflash2-d1.sh` (one gpu-wait job): kernel bench, then three resident A/Bs over the 20 mtp-prompts,
BARO_TMAX 16384, GEN 256 (not max_tokens 16000: 20 prompts x 16000 tokens is hours per arm; short-runs rule).

### Predictions (frozen before the timed run)

| id | claim | pass if |
|---|---|---|
| K1 | WMMA D=4 is flat in m at 27B | m=8 / m=1 <= 1.10, both shapes |
| K2 | WMMA beats today's m>5 path | WMMA m=8 <= 0.70 x q4rowb MR 8, both shapes |
| K3 | 8 rows cost little over the k=2 window GEMV | WMMA m=8 / turbo m=3 in [1.15, 1.45] |
| E1 | FEWROW does not touch m=1 | nospec ids fw1 == fw0, 20/20 |
| E2 | the 8-row window keeps greedy ids | k7 fw1 ids == nospec on >= 18/20 (WMMA order is not bit-exact) |
| E3 | fewrow wins the 8-row window end to end | k7 tok/s fw1 / fw0 >= 1.15 |
| E4 | trunk time of one 8-row window | T_verify8 (attn+ssm+ffn+head per window, profile arm) in [30, 45] ms |
| E5 | break-even acceptance | tau = 68.72 x (T_verify8 + T_draft_est 5 ms) in [2.4, 3.5]: GO (brief stops at tau > 6) |

T_draft_est = 5 ms: 2.30 GB draft weights read once at ~650 GB/s (3.5 ms) + 7 rows through the target LM head (~1.1 ms)
+ selector/conv (small). Revised after D2 measures it.
