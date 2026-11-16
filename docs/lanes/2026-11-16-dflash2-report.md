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

### D1 result: timing GO, ids gate FAILED for the WMMA route

Receipts: `.work/dflash2/d1/` (run 4, tree 601f691, fw1 `d97aaf7a`, fw0 `bbde51e1`, rows bench `e1ac3099`), one gpu-wait
job, about 14 GPU-minutes. Runs 1-3 are void: two refused at the 1-min load gate (other lanes' builds), one hit a megakernel
grid-barrier timeout (fail word NOT-RESIDENT on 2 of 20 requests) next to a co-tenant GPU job. Run 4 runs every arm with
`BARO_MEGA=0` and `LOAD_START_MAX=20`; load during the arms was 4-8.

Kernel, 27B shapes, real nerkyor weights, us per call (bench median):

| shape | q4rowb m=1 | turbo m=3 | q4rowb MR 8 (today m>5) | WMMA D=4 m=1 | WMMA D=4 m=8 |
|---|---|---|---|---|---|
| ffn_gate 17408 x 5120 | 62.7 | 89.3 | 210.0 | 118.6 | 118.7 |
| ffn_down 5120 x 17408 | 92.2 | 89.0 | 219.0 | 124.6 | 126.1 |

Engine, 20 mtp-prompts, GEN 256, TMAX 16384, resident arms:

| arm | median tok/s_gen | accepted / drafted | ids vs nospec fw0 (m=1 reference) |
|---|---|---|---|
| nospec fw0 (launch path) | 38.92 | - | reference |
| nospec fw1 | 38.55 | - | 3 differ |
| MTP k=2 fw1 (m=3, turbo; route not reached) | 70.94 | 3045 / 4134 (0.737) | 2 differ |
| MTP k=7 fw0 (8 rows on q4rowb MR 8) | 50.15 | 3735 / 9559 (0.391) | 2 differ |
| MTP k=7 fw1 (8 rows on WMMA D=4) | 76.72 | 3806 / 9060 (0.420) | 6 differ |
| MTP k=7 fw1 BARO_PROFILE=1 | 70.67 | 3804 / 9076 | 8 differ |

Profile arm, per 8-row window (about 1296 windows): trunk attn 4.8 + ssm 17.0 + ffn 27.0 + head 1.8 = **T_verify8 50.6
ms** with sub-block syncs; the MTP draft of 7 steps took 10.1 ms. Unprofiled estimate from the k7 fw1 arm: 3.94 tokens per
window at 76.72 tok/s = 51.3 ms per cycle, minus the ~8-10 ms MTP draft = **T_verify8 about 41-43 ms**.

| id | result | verdict |
|---|---|---|
| K1 | m=8 / m=1 = 1.001 (gate), 1.012 (down) | PASS |
| K2 | WMMA m=8 / q4rowb MR 8 = 0.565, 0.576 | PASS |
| K3 | WMMA m=8 / turbo m=3 = 1.33, 1.42 | PASS |
| E1 | nospec fw1 vs fw0: 3 of 20 differ | FAIL: serve mode sets `replay_m=MROWS` (`serve/engine.mojo:891`), so prompt-replay windows of 5-8 rows take the WMMA route. FEWROW is not m=1-only. |
| E2 | k7 fw1: 14/20 equal to the m=1 reference | FAIL. Controls on the shipped kernels: k2 18/20, k7 fw0 18/20, and the two fw1 k7 runs disagree with each other (6 vs 8). The WMMA route adds about 4 flips over this pack's baseline of 2. |
| E3 | k7 fw1 / fw0 = 1.53 | PASS |
| E4 | 50.6 ms profiled, ~42 ms unprofiled | FAIL as frozen (profiled number above 45) |
| E5 | tau = 68.72 x (T_verify8 + 5 ms) = 3.23 (unprofiled) to 3.82 (profiled); 3.33 against this pack's own k=2 (70.94) | PASS of the brief's line (tau <= 6) and of the plan's "<= ~4" |

Findings beyond the predictions:
- Greedy ids on this pack are not stable even on shipped kernels (2 of 20 flip at k=2 and k=7 fw0). An ids-equality gate
  at 20/20 cannot pass here for any arm. A gate for a non-bit-exact window needs the teacher-forced agreement gate
  (`BARO_FORCE`) with a same-arm control (memory: P5b bar unpassable on base).
- MTP at k=7 on the WMMA route already beats MTP k=2: 76.72 vs 70.94 tok/s (1.08x, same job), tau 3.94 at k=7. Plan P0
  (k sweep) should include k = 4..7 with BARO_FEWROW=1.
- The cost of the 8-row window is the SSM (17 ms, linear in m) and the FFN at 400 GB/s WMMA (27 ms). A bit-exact route
  (k7 fw0) leaves tau_break at about 4.7: still under 6.

Verdict: the timing falsifier passes (tau_break 3.2-3.8). The ids part of the gate fails for the WMMA route, and the brief's
D3 gate ("greedy ids equal to no-spec on 20 prompts") cannot pass on this pack for any arm (control 18/20). Decision for
the boss below; D2 (drafter) does not depend on it and continues.

Decision for the boss: D3 gate = teacher-forced agreement vs the m=1 arm with a same-arm control (recommended), or keep
greedy ids and run D3 on the bit-exact q4rowb route (tau_break about 4.7).
