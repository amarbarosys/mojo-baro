# Lane KQ-MMQ report: K-quant decode inside the prefill GEMM's B staging (run 10)

Branch `lane-kq-mmq`, worktree `.work/lanes/kq-mmq`, from main `1055e6d`, 2026-10-26. Brief `.work/briefs/kq-mmq.md`,
prereg `bench/llama-stint-protocol.md` run 10 (frozen on main, untouched; Result section appended). Receipts
`exchange/receipts/kq-mmq/`. Not merged.

## Verdict

The Q4_K / Q6_K unpack now runs inside the B staging of the LDS-pipelined WMMA GEMM; run 9's f16 scratch round trip and
its 142.6 MB are gone. Prefill on the Ornith Q4_K_M kq pack: **1024 tokens 0.259 s vs llama.cpp 0.298 s (0.87x), 16384
tokens 4.539 s vs 5.662 s (0.80x)**, from 0.288 / 5.036 s (0.97x / 0.89x) in run 9. **All four frozen speed bands hit**,
the agreement, VRAM, decode and run-tests gates pass. One band was hit only at its floor and one kernel shape sits at
parity; both are reported below.

| gate | result | receipt |
|---|---|---|
| CPU preflight | PASS `b95072320032` (`bench/preflight.sh` on the committed tree `7f5a1c0` + `dc7fd33`: ci-checks, 27 builds, cargo) | `preflight.txt` |
| ISA | 26 `amar_matmul_prefill_kq` instances in the engine, VGPR 159..224, **spills 0**, LDS 20..32 KB, `flat_work_group_size` 256 | `isa-engine.txt`, `isa-test.txt` |
| `test_kq_prefill_gemm` + fp64 oracle | PASS, 12 cases (Q4_K 12288x4096, Q4_K 32x4096, Q6_K 4096x12288; m 1, 17, 128, 1024): lds arm worst err/bar 0.50 on ref16 (run 9's wmma arm 0.50), lds vs wmma max 7.7e-5; `ACC` instance = 2x plain output bit for bit | `test-oracle.txt` |
| agreement, PREFIX p1024, 20 prompts, control `BARO_PREFILL=0` | candidate median 93.75 min 78.12 = control 93.75 / 78.12: **PASS** (amended bar). Per prompt +1 +1 +1 -1. Same on the knob build before the A/B | `agree/`, `agree-p1/` |
| same-job A/B vs run 9's route (knob build `8d60892`, 3 x 2 interleaved, 1024 tokens) | 0.287 vs 0.297 s = **1.033x**; predicted 1.03-1.15x: inside, at the floor | `ab/` |
| speed, `kq-prefill-stint.sh`, alone on the card | **1024: 0.259 s vs 0.298 s = 0.87x; 16384: 4.539 s vs 5.662 s = 0.80x**. Predicted 0.22-0.30 s, 4.2-5.2 s, 0.75-0.95x, 0.75-0.92x: **all inside** | `stint/` |
| VRAM, `kq-vram-check.sh` | after_alloc_bufs 15,944,912,896 -> 15,802,306,560 B = **-142.6 MB** (predicted -100 to -143); after_first_token -142.4 MB | `vram/` |
| decode unchanged, `kq-decode-check.sh` | replay ids 20/20 = main, median 99.83 vs 99.80 tok/s_gen (1.0003); prefill arm 20/20, 100.01 (1.0022): **PASS** | `decode/` |
| `./run-tests.sh` | **PASS** (alone under `--vram 22`) | `run-tests.log` |

## Misses, stated

1. **A/B band hit at its floor (1.033x of 1.03-1.15x).** The band was built on run 9's dequant share of 0.12, measured in
   an overlapped run; alone on the card the share is 0.063 (`ab/profile-lines.txt`), so the fold's ceiling at 1K was about
   6%, not 12%. The kernel then gained another 11% on the gate shape from the hoisted loads and the U = 8 unroll, which
   the stint (0.259 s) reflects and the A/B (taken at `8d60892`, before that commit) does not. The A/B was not rerun:
   the knob and the old route are deleted; rerunning it means checking out `8d60892`.
2. **Q6_K ffn_down at parity (1.04x of run 9's path per kernel; 0.81x on the first build).** Falsified causes: unaligned
   210-byte superblocks (aligned loads: 1728 vs 1727 us), a workgroup tail at 256 WGs (the 256-WG Q4_K shape costs the
   same per FLOP as the 768-WG one), the 64x128 tile (worse). Left, per FLOP: Q6_K attn_qkv costs 1.17x of Q4_K
   attn_gate at the same K = 4096, and Q6_K ffn_down at K = 12288 costs 1.16x of attn_qkv again. The next lever is a
   wavewait capture of the two Q6_K instances (decode ALU vs load issue).
3. **Decode-check script premise.** `kq-decode-check.sh` assumed main replays on kq packs; since run 9 merged, main
   prefills too, and the first run failed its own read-back (p03-story main: prefill rows 19). The main arm now runs with
   `BARO_PREFILL=0` (commit `dc7fd33`); the rerun passed. The first run's engine numbers were not used.

## What landed (commits on the lane)

| commit | concern | loc |
|---|---|---|
| `8d60892` | `amar_matmul_prefill_kq` (`kernels/matmul_prefill_kq.mojo`): Q4_K / Q6_K sub-blocks decoded to f16 in the B staging of the LDS-pipelined WMMA GEMM (template `matmul_prefill_lds.mojo`), bf16 rows cast to f16 in the A staging, f16 WMMA, f32 accumulate, `ACC` into the residual; `prefill_rows.kq_gemm_lds` launcher (tiles as the q4 route, N = 32 on one wave-wide tile); `BARO_KQ_MMQ` knob for the A/B; test lds arm + bit-exact `ACC = 2x` check; oracle gates the lds arm; `bench/kq-mmq-ab.sh` | kernel 170, +37 prefill_rows, +22 test, +6 oracle, 37 A/B |
| `21f76fa` | header / scale loads once per superblock, Q6_K high bits once per step pair, K-step unroll `U` per kind (`KQ_U_Q4K = 8`, `KQ_U_Q6K = 4`, swept 1/2/4/8); `bench/bench_kq_prefill.mojo` (cold-weight kernel receipt, four real shapes) | kernel 160 -> 199, bench 109 |
| `4810a11` | run 9's scratch route removed: `KqPf`, `kq_ws_d` / `kq_x16_d` / `kq_ct_d` (142.6 MB on kq packs), the dequant profile term, the knob and `kq-mmq-ab.sh`; `bench/kq-vram-check.sh` | window -62, harness -5, engine -1, +40 vram |
| `dc7fd33` | `kq-decode-check.sh` main arm with `BARO_PREFILL=0` (main prefills kq packs since run 9) | 11 |
| `7f5a1c0` | protocol run 10 Result, README row, BASELINE section, KERNELS.md census | docs |
| `0065800` | `tools/isa-receipt.py --summary SUBSTR`: one line per instance, exit 1 on spills | +25 |
| (local) | this report `exchange/lane-KQ-MMQ-report.md` + receipts `exchange/receipts/kq-mmq/` (exchange/ is gitignored), mirror `.work/briefs/kq-mmq-report.md` | |

Brief estimate M; engine-side delta about 200 lines of kernel + launcher, 140 removed, plus 150 of bench and gates.

## How the kernel works

One 32-wide K step stages, per column, the two 16-element runs that share one 16-byte nibble load: Q4_K pair `p`,
half `hh`, both nibbles (sub-blocks `2p` and `2p+1`); Q6_K `g` and `g+2` of one `(h, t)`. The A tile for the step is the
matching two 16-runs (both inside one 128-byte line of the row), so every B byte is loaded once per step and A traffic
equals the contiguous schedule's. 128 threads stage B (one column each, two `kq_lane16`-order decodes to f16), all 256
stage A (two 16-byte chunks each, cast bf16 to f16); the WMMA loop is the `matmul_prefill_lds` schedule unchanged
(XOR-swizzled LDS, one barrier per step, prefetch one step ahead). The decoded f16 values are exactly the ones run 9
wrote to its scratch, so the oracle numbers are unchanged. The Q4_K header (d, dmin, 12 scale bytes) and the Q6_K
scales + d load once per superblock, the Q6_K high bits once per step pair; with `U = 8` the step offsets and scale
indices are constants.

## Kernel receipts (`bench/bench_kq_prefill.mojo`, cold weights, m = 1024, us per GEMM, median of 7 x 8)

| shape | run 9: dequant + pipe | this kernel (U) | ratio | U sweep 1 / 2 / 4 / 8 |
|---|---|---|---|---|
| ffn_gate Q4_K [12288, 4096], 768 WGs | 173 + 1664 = 1837 | **1283** (8) | **1.43x** | 1433 / 1519 / 1474 / 1283 |
| attn_gate Q4_K [4096, 4096], 256 WGs | 47 + 518 = 564 | **430** (8) | **1.31x** | 487 / 502 / 486 / 430 |
| attn_qkv Q6_K [8192, 4096], 512 WGs | 125 + 1032 = 1157 | **1003** (4) | **1.15x** | 988 / 1025 / 1003 / 1018 |
| ffn_down Q6_K [4096, 12288], 256 WGs | 191 + 1619 = 1810 | **1741** (4) | **1.04x** | 1812 / 1798 / 1741 / 1761 |

Receipts `bench-kernel-v1.txt` (first kernel: 1385 / 2027 on gate / down), `-v2` (B decode on all 256 threads: 1432 /
2084, slower: two waves load the same bytes, so the kernel is B-load-issue bound), `-v3` (8x unrolled superblock
loop: 1333 / 2168, VGPR 220-256 with spills), `-v4` (runtime loop with hoisted loads: 1471 / 1832), `-usweep`
(the U parameter), `-asplit` (A staging on the non-B threads only: 1329 / 1750, no gain), `-q6k-aligned-diagnostic`
(Q6_K loads forced 16-byte aligned, wrong values: 1728 vs 1727 us, alignment is not the limiter), `-tile-by-grid`
(64x128 tile on the 256-WG shapes: 2061-2151 us, worse), `-final` (the table). The 256-WG Q4_K shape costs the same
per FLOP as the 768-WG one, so the Q6_K down shape is not a workgroup tail: Q6_K's decode is about 17% heavier per
FLOP at K = 4096 and the K = 12288 shape adds about 16% more. Both are the open kernel items.

## GPU budget and process

GPU jobs this lane, all `gpu-wait run --vram 22`: byte test + oracle x3 (about 1 min each), kernel micro-bench x8 (about
0.5 min each), agreement x2 (4 min each), A/B (2 min), stint (1 min), decode check x2 (0.5 min failed read-back, 3 min),
VRAM (1 min), run-tests (2 min): about 26 GPU minutes, no overlap (the run 9 mistake). Every kernel variant was gated
by the oracle before its timing was read; the one wrong-values diagnostic (aligned Q6_K loads) was never built into an
engine. Preflight ran after the docs commit on the final tree. Kernel source carries zero comments; rationale is in the
commit bodies (`8d60892`, `21f76fa`, `4810a11`).
