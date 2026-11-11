# lane-q4x-rows: STOPPED at step 1, the dense R-row GEMV is not the limiter

Branch `lane-q4x-rows` (main 9b5dcb5 + harness cherry-pick b5f0c90). No kernel written, no prereg written (the brief puts the
prereg after step 1, and step 1 ends the lane). Not merged.

## Method
`bench/q4x-rows-trace.sh`: one gpu-wait job, one binary (sha 8e7e0bd73ea79a0b), prompt p03-story, 64 tokens, 16K window, rocprofv3
`--kernel-trace --memory-copy-trace` of plain decode (A) and `Q4X_SPEC=2` (K2, 3-row windows) and `Q4X_SPEC=4` (K4, 5-row windows).
Ids identical in all three arms (md5 a05f7f5b). Real pack tensors in real order, cold by construction (36 layers stream through
the 96 MB Infinity Cache). This replaces the isolated microbench: the engine trace already contains every R=1 launch (T=1) and
every R=4 tile launch (T=2 to 4; T=5 is 2 tiles) on the same tensors. The tracer slows launches, so the numbers below are for
ratios and shares, not for speed claims. Receipts: `exchange/receipts/q4x-rows/` (raw CSVs are 14 MB each and stay in `.work/q4x-rows/.work/trace1`).

## Result 1: dense GEMVs already amortize the weight read
Dense = grid tiles 1 (attention and SSM projections, shared expert, head, hc down/up). Time-weighted per launch, same shapes in both arms:

| window | R=3..4 tile / R=1 | R=5 (2 tiles) / R=1 |
|---|---|---|
| K2 (3 rows) | 1.41 | |
| K4 (5 rows) | | 1.36 |

Per shape (us per launch, A -> K2): gx40 15.6 -> 17.1 (1.10x, 4150 launches, the most frequent), gx80 1.27x, gx20 1.75x,
gx192 1.75x, gx512 1.88x. The LM head tile 31040 blocks: 774 us at R=1 -> 1679 us (22 launches). The brief's stop line is 1.3x; the
measured 1.36 to 1.41 is slightly above it, so the literal rule is not met, but see the ceiling in result 3.

## Result 2: where the verify-window device time grows (gen window of 63 tokens, ms)
| family | A | K2 | K4 |
|---|---|---|---|
| gemm (dense + routed experts) | 489.9 | 734.3 | 726.9 |
| fmv (bf16 GEMV, T>1 only is multi-row) | 27.2 | 77.2 | 65.6 |
| hcdown + hcup + gnorm (fused at T=1 only) | 230.1 | 73.0 | 63.2 |
| hcmix (unfused path of T>1) | 0 | 6.1 | 7.0 |
| router, delta, attn, copy, swiglu, other | 182 | 120 | 108 |
| kernel busy total | 929 | 1011 | 971 |
| wall (traced) | 1934 | 2202 | 2860 |
| busy / wall | 48% | 46% | 34% |

Whole-run gemm split by launch shape (`gemm-by-shape.tsv`): dense A 494 ms, K2 556 ms; tiled (routed experts, avg 14.2 tiles per
launch in K2 against 8 at T=1) A 176 ms, K2 358 ms, K4 422 ms. The routed-expert tiled GEMM costs 3.45x (gx40) and 2.72x (gx20) per
launch at about 1.8x the tiles: more distinct experts per layer plus a 1.9x dearer R=4 tile. That is +182 ms of the +245 ms gemm growth.
A window also loses the fused T=1 kernels (hcdown, hcup, gnorm) and pays gemm gx1280 (48 ms) + fmv (+50 ms) + hcmix instead.

## Result 3: even a perfect kernel cannot reach B/A < 0.9
- The GPU is idle for 52% of the plain decode wall (kernel busy 929 of 1934 ms), and idle per generated token does not fall with the
  window: A 16.0 ms/token, K2 18.9 ms/token (traced). A window removes launches (22.9k -> 17.1k) but not the host stalls.
- Bound: remove ALL the extra gemm and fmv time in K2 (+294 ms) and K2 wall is about 2202 - 294 = 1908 ms against A 1934 ms: B/A about
  0.99 (traced numbers, idle held at the measured K2 value). Removing only the dense part (+62 ms gemm, +50 ms fmv) gives about
  2202 - 112 = 2090 ms, B/A about 1.08. The brief's target 0.9 needs the idle time down, not the dense kernel.
- Consistent with the R5 fit (0.2 ms of verify cost per expert miss; verify misses/round 60 at K2, 74 at K4; `lane-Q4X-R5-report.md`).

## Verdict and next step
STOPPED. The dense R-row GEMV (this lane's step 3) can buy at most about 5% of K2 wall (112 of 2202 ms); the 0.9 target is out of its reach.
Two levers carry the number, both outside this brief:
1. Host idle (52% of wall): the per-layer router -> host -> expert DMA round trip. Fixing it helps plain decode and windows.
2. Routed-expert tiled GEMM at R=4: 1.9x per tile, plus 1.8x the tiles. Sharing experts across the window rows (35% consecutive
   overlap, `2026-10-09` gguf-experts note) is the only way the bytes can amortize.
Say the word and I take lever 1 or 2 with a prereg.

NOT MEASURED: an isolated R=1,2,3,5 microbench on a fixed tensor set; the traced run is one prompt and the tracer perturbs launch gaps.
