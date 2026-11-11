# Article 06 claims: every number in `docs/articles/06-flash-next-on-24gb.md`

Method (`verify-ai-work`: source over summary). Each row is one sentence or number of the article, the value as the
source prints it, and the source line that carries it. `exchange/receipts/article06/claims-check.py` holds the same
rows as data; it opens each source, finds the line by a regular expression that must match the value, and writes this
table (`python3 -I exchange/receipts/article06/claims-check.py --write`). A row whose line is not found prints FAIL
and the script exits 1; the last run printed `187 claims, 0 FAIL`.

- **CHECKED**: the cited line matches the value, and I read the line. Where a lane report quotes a receipt, the table
  medians were also recomputed from the raw A/B receipts (`recompute-medians.py`, output `recompute-medians.txt`), and the
  model sizes from the GGUF headers (`gguf-sizes.py`, `gguf-sizes.txt`).
- **CHANGED**: the article says something other than the brief's thesis or outline, because the source does.
  The six changes: 63 GB is 66.4 GB (two shards, 66,423,878,624 bytes); "seven rounds" is five rounds with a
  before/after in the chain; "119 to 17" carries its instrument (17 on the profile line at the first r3c commit, 18
  in the final binary's gate job, about 20 on the generation-only timer); "output byte-identical" is token ids equal on
  both 16K prompts plus a byte test of the kernel at nine lengths; NVMe "1.4 to 2.8 GB/s" is 1.4 to 2.4 at expert-sized
  pieces (2.8 is the 64 MB row); the Q2_0 lane bandwidth after r3b is 332 GB/s in the raw trace and 333 in the lane report.
- **DERIVED**: arithmetic recomputed by the script.
- Paths are repo-relative. `commit X body line N` is the Nth line of `git log -1 --format=%B X`.

| # | sentence or number in the article | value in the source | source file:line (or commit body line) | status |
|---|---|---|---|---|
| 1 | 48 layers | NL = 48 | serve/q4x.mojo:87 | CHECKED |
| 2 | 48 layers (file) | layers 48 first 0 last 47 | exchange/receipts/article06/gguf-sizes.txt:2 | CHECKED |
| 3 | 512 experts per layer | NE = 512 | serve/q4x.mojo:89 | CHECKED |
| 4 | 512 experts (tensor shape) | [2560, 640, 512] Q2_0 | exchange/receipts/article06/gguf-sizes.txt:1 | CHECKED |
| 5 | 10 routed per token | TOPK = 10 | serve/q4x.mojo:90 | CHECKED |
| 6 | 2-bit Q2_0 pack, GSQ-RCO | Q2_0 GSQ-RCO pack | exchange/lane-Q4X-R1-report.md:3 | CHECKED |
| 7 | file is 66.4 GB | sum 66423878624 = 66.42 GB (brief said 63 GB) | exchange/receipts/article06/gguf-sizes.txt:6 | CHANGED |
| 8 | Mojo 1.1.0 | Mojo 1.1.0 | exchange/lane-Q4X-R1-report.md:4 | CHECKED |
| 9 | RX 7900 XTX, 64 GB DDR5, Ryzen 7 7800X3D, 2 TB NVMe | 7800X3D ... 64 GB DDR5, RX 7900 XTX, NV3 2 TB | docs/BIG-MODELS.md:18 | CHECKED |
| 10 | 24 GB VRAM | total=24.0 GiB | exchange/receipts/q4x-serve16k/item2/arm.txt:3 | CHECKED |
| 11 | 119 ms/token start | 119 (105..142) | exchange/lane-Q4X-R1-report.md:10 | CHECKED |
| 12 | 17 at the end (profile line, A/B at the first r3c commit; thesis said 17 without the qualifier) | 17 (16..19) | exchange/lane-Q4X-R3C-report.md:14 | CHANGED |
| 13 | last gate job read 18 (17..25) | gate run 18 (17..25) | exchange/lane-Q4X-R3C-report.md:15 | CHANGED |
| 14 | generation-only timer reads about 20 | 22.07 -> 20.71 (r5 plain decode) | exchange/lane-Q4X-R5-report.md:15 | CHECKED |
| 15 | five rounds (brief said seven) | r1, r3a, r2, r3b, r3c = 5 rows with a before/after in the 119 to 17 chain | exchange/lane-Q4X-R3C-report.md:13 | CHANGED |
| 16 | 16K decode 77.3 ms/token (clean-tree rerun, A median) | A median 77.276 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:9 | CHECKED |
| 17 | amar_q4x_attn 54.7 ms/token at 16K | kernel 54.696 | exchange/receipts/q4x-serve16k/item3/trace-long-16k-context.txt:10 | CHECKED |
| 18 | 27.4 ms/token after split attention | B median 27.424 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:9 | CHECKED |
| 19 | same token ids out (2 prompts) plus byte-equal kernel outputs; thesis said output byte-identical | IDENTITY PASS: 2 of 2 prompts equal across A1 B1 B2 A2 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:8 | CHANGED |
| 20 | byte-equal kernel outputs | G1 PASS ... byte-equal at 9 lengths | exchange/receipts/q4x-serve16k/boss/g1-clean.txt:10 | CHECKED |
| 21 | experts 34.0 GB, 3.6 GB everything else in shard 1 | shard 1 experts 33.97 GB; other 3.64 GB | exchange/receipts/article06/gguf-sizes.txt:3 | CHECKED |
| 22 | (same) 3.6 GB | shard 1 other 3.64 GB | exchange/receipts/article06/gguf-sizes.txt:4 | CHECKED |
| 23 | dense trunk lives in VRAM | dense on device 3628707840 bytes | exchange/receipts/q4x-strata/r1-ab20-A-vs-B.txt:2 | CHECKED |
| 24 | shard 2 is one 28.8 GB per-layer token-embedding table | per_layer_token_embd 28.8 GB, 1 tensor | exchange/receipts/article06/gguf-sizes.txt:5 | CHECKED |
| 25 | read 16 rows at a time | the PLE table is read 16 rows at a time | serve/q4x.mojo:9 | CHECKED |
| 26 | 10 of 512, about 0.66 GB per token, 2% of the set | routed experts ~0.66 GB (2% of the expert set) | exchange/q4x-strata-plan-2026-10-10.md:23 | CHECKED |
| 27 | three runs per row, medians | Three runs per row; median of 3 | docs/BIG-MODELS.md:18 | CHECKED |
| 28 | RAM read 54.0 GB/s, 2.3 GB, 16 threads | 54.0 | docs/BIG-MODELS.md:23 | CHECKED |
| 29 | pinned to VRAM 15.5 at 1 MB, 28.5 at 64 MB | 15.5 / 23.8 / 27.4 / 28.5 / 28.8 for 1 / 4 / 16 / 64 MB / 1 GB | docs/BIG-MODELS.md:27 | CHECKED |
| 30 | pageable to VRAM 0.6 GB/s at 1 MB | 0.6 / 2.4 / 7.5 / 15.1 / 26.9 | docs/BIG-MODELS.md:28 | CHECKED |
| 31 | NVMe random 0.86 MB, QD 1/4/16: 1.39 / 1.94 / 1.99 | 1.39 / 1.94 / 1.99 | docs/BIG-MODELS.md:32 | CHECKED |
| 32 | NVMe random 1.35 MB: 1.89 / 2.43 / 2.14 (range 1.4 to 2.4 across both rows; brief said 1.4-2.8) | 1.89 / 2.43 / 2.14 | docs/BIG-MODELS.md:33 | CHANGED |
| 33 | NVMe 9% of the pinned bus at 1 MB (low end, derived) | 1.39/15.5 = 0.090 | arithmetic | DERIVED, recomputed |
| 34 | NVMe 16% of the pinned bus at 1 MB (high end, derived) | 2.43/15.5 = 0.157 | arithmetic | DERIVED, recomputed |
| 35 | worst single reads 50 to 660 ms | the worst single read took 50-660 ms | docs/BIG-MODELS.md:37 | CHECKED |
| 36 | expert slot 1.38 MB | 1766400 -> 1382400 B | exchange/lane-Q4X-R3A-report.md:28 | CHECKED |
| 37 | expert region 35,129 MiB registered | registered mmap 35129 MB (engine prints bytes >> 20) | exchange/receipts/q4x-strata/r3a-ab20-4arms.txt:3 | CHECKED |
| 38 | (unit) engine prints MiB | (ehi - elo) >> 20 | serve/q4x.mojo:469 | CHECKED |
| 39 | a miss is three copies from the mmap pages, no staging memcpy | a miss is three `enqueue_copy` calls from the page-cache pages | exchange/lane-Q4X-R3A-report.md:43 | CHECKED |
| 40 | each row: A then B per prompt, 20 prompts x 32 teacher-forced tokens, one process per prompt | Same job, A then B per prompt, 20 prompts x 32 teacher-forced tokens | exchange/lane-Q4X-R1-report.md:13 | CHECKED |
| 41 | r1: 119 (105..142) to 37.5 (32..41), recomputed from the raw receipt | median 119.0 min 105 max 142 / 37.5 min 32 max 41 | exchange/receipts/article06/recompute-medians.txt:2 | CHECKED |
| 42 | r1: 37.5 (32..41) | **37.5** (32..41) | exchange/lane-Q4X-R1-report.md:11 | CHECKED |
| 43 | r1: syncs per token about 530 to 49 | Syncs per token: ~530 -> 49 | exchange/lane-Q4X-R1-report.md:45 | CHECKED |
| 44 | r3a: 37.5 to 24 (22..30) | **24** (22..30) | exchange/lane-Q4X-R3A-report.md:14 | CHECKED |
| 45 | r3a: 42 to 24 in the same job | 42 -> 24 against arm A of this job | exchange/lane-Q4X-R3A-report.md:19 | CHECKED |
| 46 | r3a: 37.5 -> 24 against round-1 receipt | 37.5 -> 24 ms/token against the round-1 receipt | exchange/lane-Q4X-R3A-report.md:19 | CHECKED |
| 47 | r3a: 12,064 slots up from 6,078 at the same VRAM | 6078 -> 12064 slots at the same VRAM | exchange/lane-Q4X-R3A-report.md:28 | CHECKED |
| 48 | r3a: warm list of the most-used experts per layer | warm the most-used experts per layer at start | exchange/lane-Q4X-R3A-report.md:32 | CHECKED |
| 49 | r3a: misses 24.8% to 11.8% | 24.8% ... 11.8% | exchange/lane-Q4X-R3A-report.md:14 | CHECKED |
| 50 | r3a: R2 arm 24.8% | R2 + items 4-5 ... 24.8% | exchange/lane-Q4X-R3A-report.md:13 | CHECKED |
| 51 | r2: 24 (23..67) to 23 (21..26), 1371 dispatches | 24 (23..67) 1768; 23 (21..26) 1371 | exchange/lane-Q4X-R2-report.md:15 | CHECKED |
| 52 | r2: doorbell alone 23 to 23, 1323 dispatches | 23 (22..24) 1323 | exchange/lane-Q4X-R2-report.md:16 | CHECKED |
| 53 | r2: doorbell 23 -> 23 flagged (brief listed fused launches plus doorbell as one step to 23) | measured no gain (23 -> 23 ms/token) | exchange/lane-Q4X-R2-report.md:6 | CHANGED |
| 54 | r2: fused launches 34 to 25 per layer | perf(q4x): fuse the fixed-order small launches, 34 -> 25 per layer | commit d7d838c body line 1 | CHECKED |
| 55 | r3b: 22 (21..28) to 18 (17..22) | 22 (21..28) ... **18** (17..22) | exchange/lane-Q4X-R3B-report.md:12 | CHECKED |
| 56 | r3b: baseline 22 | main `18cea6d` | 22 (21..28) | exchange/lane-Q4X-R3B-report.md:11 | CHECKED |
| 57 | r3b: Q2_0 unpack vectorized + delta four groups | Q2_0 unpack vectorized + delta four groups | exchange/lane-Q4X-R3B-report.md:12 | CHECKED |
| 58 | r3c: 19 (17..32) baseline | main `d5bd30b` | 19 (17..32) | exchange/lane-Q4X-R3C-report.md:13 | CHECKED |
| 59 | r3c: Q5_K slower and went back; K-quant types | Q5_K back on the generic lane; Q5_K 1.17 -> 1.28 with kq2, slower, withdrawn | exchange/lane-Q4X-R3C-report.md:31 | CHANGED |
| 60 | r3c: types Q3_K, Q6_K, Q4_K, IQ4_XS carry two rows per wave | kq2 for Q3_K/Q6_K/Q4_K/Q5_K/IQ4_XS; final Q5_K back | exchange/lane-Q4X-R3C-report.md:14 | CHECKED |
| 61 | profile line = all step time over all tokens, integer | prof ms/token ... Float64(eng.prof[3]) / 1e6 / nt; nt = len(eng.toks) | serve/q4x.mojo:1898 | CHECKED |
| 62 | (nt is all tokens) | var nt = Float64(max(len(eng.toks), 1)) | serve/q4x.mojo:1897 | CHECKED |
| 63 | r5 launch fusions 22.07 to 20.71, 1.066x | plain decode 22.07 -> 20.71 ms/token (1.066x) | exchange/lane-Q4X-R5-report.md:15 | CHECKED |
| 64 | 20.0 ms/token in the attention lane's 64-token runs | 20.006 vs 20.041 ms/token (1.0017), 20 prompts x 64 ids | docs/BASELINE.md:660 | CHECKED |
| 65 | three milliseconds between instruments (derived) | 20.0 - 17 = 3 = 3.006 | arithmetic | DERIVED, recomputed |
| 66 | r2 ended 23 / r3b baseline 22 | 23 ... 22 | exchange/lane-Q4X-R3B-report.md:11 | CHECKED |
| 67 | r3b ended 18 / r3c baseline 19 | 18 ... 19 | exchange/lane-Q4X-R3C-report.md:13 | CHECKED |
| 68 | r1 swapped one token on each of 2 prompts (p02, p14) | p02 93.75 (A 96.88) and p14 100 (A 96.88) swap one token each | exchange/lane-Q4X-R1-report.md:27 | CHECKED |
| 69 | r3a: all arms same ids on every prompt | Every arm produced the same ids on every prompt | exchange/lane-Q4X-R3A-report.md:17 | CHECKED |
| 70 | r2 fusions: ids identical 20/20 | identical 20/20 | exchange/lane-Q4X-R2-report.md:15 | CHECKED |
| 71 | doorbell 19 of 20 | 19/20 identical | exchange/lane-Q4X-R2-report.md:16 | CHECKED |
| 72 | r3b 19 of 20 | 19/20 identical | exchange/lane-Q4X-R3B-report.md:12 | CHECKED |
| 73 | first K-quant step 16 of 20 | 16/20 identical | exchange/lane-Q4X-R3C-report.md:14 | CHECKED |
| 74 | gate 99.06% at the start, control 98.91% | ours 99.06% vs llama.cpp-CPU control 98.91% | exchange/lane-Q4X-R1-report.md:25 | CHECKED |
| 75 | gate 99.38% at the end | 99.38% PASS (20/20) | exchange/lane-Q4X-R3C-report.md:15 | CHECKED |
| 76 | r3a prediction misses 24 -> 13% | misses 24 -> 13% (8..18) | exchange/lane-Q4X-R3A-report.md:32 | CHECKED |
| 77 | r3a measured misses 11.8% | 24.8 -> 11.8% | exchange/lane-Q4X-R3A-report.md:32 | CHECKED |
| 78 | r2 prediction 23 -> 19.5 | prediction 23 -> 19.5, bounds 18..21): **MISS, 23 -> 23** | exchange/lane-Q4X-R2-report.md:31 | CHECKED |
| 79 | r2: 48 router downloads per token (host path before the doorbell) | the 48 router downloads and the logits | exchange/lane-Q4X-R1-report.md:16 | CHECKED |
| 80 | r2: launches 1371 to 1323 | 1371 ... 1323 | exchange/lane-Q4X-R2-report.md:16 | CHECKED |
| 81 | r2: kernel busy 17.88 to 18.55 | 17.88 -> 18.55 ms/token | exchange/lane-Q4X-R2-report.md:35 | CHECKED |
| 82 | r2: one block softmax and top-10 costs about what host loop and round trip cost; GPU busy ~78% | ~78% of the unprofiled 23 ms either way | exchange/lane-Q4X-R2-report.md:36 | CHECKED |
| 83 | r2: remaining ~5 ms of gaps is host enqueue of ~1320 dispatches | ~5 ms/token of gaps are host enqueue time for ~1320 dispatches | exchange/lane-Q4X-R2-report.md:36 | CHECKED |
| 84 | r2: doorbell flipped a near-tie on 1 of 20 prompts | not byte-identical to main on 1 of 20 prompts (near-tie flips from the device exp) | exchange/lane-Q4X-R2-report.md:7 | CHECKED |
| 85 | r3b: ~660 MB/token at ~147 GB/s (named by r2's trace) | slot GEMV moves ~660 MB/token at ~147 GB/s | exchange/lane-Q4X-R2-report.md:45 | CHECKED |
| 86 | 960 GB/s card | At 960 GB/s the dense part alone floors at ~3.7 ms/token | exchange/q4x-strata-plan-2026-10-10.md:23 | CHECKED |
| 87 | r3b: rows-per-wave layout 149 -> 147 GB/s | ~149 -> ~147 | exchange/lane-Q4X-R3B-report.md:22 | CHECKED |
| 88 | r3b: 16 scalar inserts per 16 weights, issue-bound | built each 16-wide dequantised vector with 16 scalar inserts | exchange/lane-Q4X-R3B-report.md:33 | CHECKED |
| 89 | r3b: 5.01 to 2.21 ms/token, 147 to 333 GB/s | 5.01 | **2.21** | ~147 -> **~333** | exchange/lane-Q4X-R3B-report.md:23 | CHECKED |
| 90 | raw receipt: r3b q2_dense layout change 5.01 ms at ~147 GB/s (B1) | q2_dense 5.01 ms/token ~147 GB/s | exchange/receipts/q4x-strata/r3b-rocprof-kernels.txt:12 | CHECKED |
| 91 | raw receipt: r3b FINAL q2_dense 2.21 ms/token ~332 GB/s (report rounds to 333; article says 332) | 2.21 ms/token q2_dense ~332 GB/s | exchange/receipts/q4x-strata/r3b-rocprof-kernels.txt:42 | CHANGED |
| 92 | raw receipt: r3b FINAL kernel busy 14.18 | FINAL 5c308d3 ... kernel busy 14.18 ms/token | exchange/receipts/q4x-strata/r3b-rocprof-kernels.txt:40 | CHECKED |
| 93 | raw receipt: r2 fused 1371/token, busy 17.88/token | r2a (d7d838c) 1371/token busy 17.88/token | exchange/receipts/q4x-strata/r2-rocprof-busy-vs-span.txt:8 | CHECKED |
| 94 | raw receipt: r2 doorbell 1323/token, busy 18.55/token | r2b (cf111eb) 1323/token busy 18.55/token | exchange/receipts/q4x-strata/r2-rocprof-busy-vs-span.txt:14 | CHECKED |
| 95 | (78% = 18/23: kernel busy over the untraced ms/token, derived) | 17.88/23 = 0.777; 18.55/23 = 0.807 = 0.777 | arithmetic | DERIVED, recomputed |
| 96 | raw receipt: r5 MTP median 20.61 -> 20.21, 1.020 | MEDIAN gen ms/token A 20.61 B 20.21 speedup 1.020 | exchange/receipts/q4x-strata/r5-spec20-receipt.txt:31 | CHECKED |
| 97 | raw receipt: r5 fusions 20.71 vs base 22.07 | MEDIAN gen ms/token A 20.71 B 22.07 | exchange/receipts/q4x-strata/r5-plain20-fusion-vs-base.txt:31 | CHECKED |
| 98 | r3b: predicted >= 450 GB/s | predicted >= 450 GB/s: short | exchange/lane-Q4X-R3B-report.md:23 | CHECKED |
| 99 | 147 / 960 = 15% (derived) | 147/960 = 0.153 = 0.153 | arithmetic | DERIVED, recomputed |
| 100 | MTP window exact 20/20, 1.02x, 20.61 to 20.21, per prompt 0.55x..1.71x | 20.61 -> 20.21 ms/token (1.02x) ... 0.55x..1.71x; ids 20/20 EQUAL | exchange/lane-Q4X-R5-report.md:12 | CHECKED |
| 101 | a 4-row GEMM launch costs 2.2 to 3.6x its 1-row sibling | an R=4 launch costs 2.2 to 3.6x its R=1 sibling | exchange/lane-Q4X-R5-report.md:52 | CHECKED |
| 102 | CPU misses: 18.2 plain vs 22.8 / 35.9 / 29.8 at N=2/4/8 | 18.2 -> 22.8 / 35.9 / 29.8 ms/token at N=2/4/8 | exchange/lane-Q4X-R5-report.md:14 | CHECKED |
| 103 | CPU misses: receipt, one prompt p03 | A gen 18.19; A-cpu2 22.83; A-cpu4 35.95; A-cpu8 29.78 | exchange/receipts/q4x-strata/r5-diag-prof-cpumiss-p03.txt:5 | CHECKED |
| 104 | N = up to N missed experts per layer on the CPU | Q4X_CPUMISS=N computes up to N missed experts per layer on the CPU | serve/q4x.mojo:53 | CHECKED |
| 105 | CPU run competed with load 6-10 | the engine run competed with 6-10 load | exchange/lane-Q4X-R5-report.md:67 | CHECKED |
| 106 | hipGraph SSM stretch within 0.2 ms, 4 prompts, killed | ids 4/4 EQUAL, decode within 0.2 ms of plain ... KILLED | exchange/lane-Q4X-R5-report.md:81 | CHECKED |
| 107 | hipGraph within 0.2 ms (line) | decode
within 0.2 ms of plain on the second run | exchange/lane-Q4X-R5-report.md:82 | CHECKED |
| 108 | raw receipt: r3a arm A 42 | arm A median 42.0 | exchange/receipts/article06/recompute-medians.txt:3 | CHECKED |
| 109 | raw receipt: r3a final arm 24 (22..30) | arm R3w median 24.0 min 22 max 30 | exchange/receipts/article06/recompute-medians.txt:6 | CHECKED |
| 110 | raw receipt: r2 main 24 (23..67) | 24.0 min 23 max 67 | exchange/receipts/article06/recompute-medians.txt:7 | CHECKED |
| 111 | raw receipt: r2 fused 23 (21..26) | 23.0 min 21 max 26 | exchange/receipts/article06/recompute-medians.txt:8 | CHECKED |
| 112 | raw receipt: r2 doorbell 23 (22..24) | 23.0 min 22 max 24 | exchange/receipts/article06/recompute-medians.txt:10 | CHECKED |
| 113 | raw receipt: r3b 18 (17..22) | 18.0 min 17 max 22 | exchange/receipts/article06/recompute-medians.txt:12 | CHECKED |
| 114 | raw receipt: r3b main 22 (21..28) | 22.0 min 21 max 28 | exchange/receipts/article06/recompute-medians.txt:11 | CHECKED |
| 115 | raw receipt: r3c 17 (16..19) | 17.0 min 16 max 19 | exchange/receipts/article06/recompute-medians.txt:14 | CHECKED |
| 116 | raw receipt: r3c main 19 (17..32) | 19.0 min 17 max 32 | exchange/receipts/article06/recompute-medians.txt:13 | CHECKED |
| 117 | raw receipt: r1 arm A 119 (105..142) | 119.0 min 105 max 142 | exchange/receipts/article06/recompute-medians.txt:1 | CHECKED |
| 118 | raw receipt: gate 99.06% (r1) | MEAN ours 99.06% ctrl 98.91% | exchange/receipts/q4x-strata/r1-gate-20x32-B.txt:41 | CHECKED |
| 119 | raw receipt: gate 99.38% (r3c final) | MEAN ours 99.38% ctrl 98.91% | exchange/receipts/q4x-strata/r3c-gate-20x32.txt:41 | CHECKED |
| 120 | short-context trace: 1244 dispatches/token | dispatches/token 1244.0 | exchange/receipts/q4x-serve16k/item3/trace-short-20prompts.txt:7 | CHECKED |
| 121 | busy 10.86 of 23.37 ms, 46.5% | busy ms/token 10.861 span 23.373 46.5% | exchange/receipts/q4x-serve16k/item3/trace-short-20prompts.txt:7 | CHECKED |
| 122 | 4.17 ms floor gaps, 2.52 mid, 5.83 host waits | floor 4.166; mid 2.519; host 5.827 | exchange/receipts/q4x-serve16k/item3/trace-short-20prompts.txt:8 | CHECKED |
| 123 | 3.02 ms memory copies | copy ms/token 3.018 | exchange/receipts/q4x-serve16k/item3/trace-short-20prompts.txt:9 | CHECKED |
| 124 | trace: 20 prompts, rocprofv3 | 20 prompts; rocprofv3 --kernel-trace --memory-copy-trace | exchange/lane-q4x-serve16k-report.md:35 | CHECKED |
| 125 | 16K decode 78 to 88 ms/token before split attention | decode at that context 78 to 88 ms/token before item 3 | exchange/lane-q4x-serve16k-report.md:32 | CHECKED |
| 126 | 87 to 94 ms/token under the tracer at 16K | 54.7 of 87-94 ms/token (trace | commit ba3594c body line 3 | CHECKED |
| 127 | 54.7 ms/token in 12 calls of 4.6 ms | `amar_q4x_attn` 54.7 ms/token, 12 calls of 4.6 ms | exchange/lane-q4x-serve16k-report.md:35 | CHECKED |
| 128 | one key per thread over 24 workgroups | walked one key per thread over 24 workgroups | commit ba3594c body line 3 | CHECKED |
| 129 | trace totals broken: span negative | busy ms/token 101.762 span ms/token -612.925 | exchange/receipts/q4x-serve16k/item3/trace-long-16k-context.txt:7 | CHECKED |
| 130 | subtracts a 9-token run from a 41-token run | n1=9 n2=41; tokens 8 -> 40 | exchange/receipts/q4x-serve16k/item3/trace-long-16k-context.txt:2 | CHECKED |
| 131 | old kernel 4.7 ms per call at 16384 keys | T 16384 us/call old 4761.7 | exchange/receipts/q4x-serve16k/item3/g1-attn-split-bytes-and-us.txt:17 | CHECKED |
| 132 | scores grid KV head x key chunk of 256, K tile in LDS, 12 query heads share it | grid kv head x key chunk of 256, K tile in LDS, 12 query heads share it | commit ba3594c body line 5 | CHECKED |
| 133 | softmax keeps the old reduction tree | strided den with the old bsum tree | commit ba3594c body line 6 | CHECKED |
| 134 | weighted sum: thread per output element, in-order adds | thread per output element, 32 loads batched ahead of in-order adds | commit ba3594c body line 6 | CHECKED |
| 135 | three kernels that keep the old summation order per element | three kernels that keep the old summation order per element | commit ba3594c body line 4 | CHECKED |
| 136 | first version 5565 vs 5040 us at 16384 keys (1.10x) | old 5040.29 split 5564.85 ratio 1.104 | exchange/receipts/q4x-serve16k/item3/g1-attn-split-first-version-slower.txt:17 | CHECKED |
| 137 | first version 6.8x slower at 256 keys | T 256 ... ratio 6.78 | exchange/receipts/q4x-serve16k/item3/g1-attn-split-first-version-slower.txt:11 | CHECKED |
| 138 | unrolled ~50 KB body, 285 us floor at 2 blocks | about 50 KB of code, cold instruction cache, 285 us floor at 2 blocks | commit ba3594c body line 9 | CHECKED |
| 139 | serial load-then-add output loop 3939 us | a serial load-then-add output loop (3939 us) | commit ba3594c body line 10 | CHECKED |
| 140 | fix: runtime d-slice loop and 32-wide batching | runtime d-slice loop and 32-wide batching fixed both | commit ba3594c body line 10 | CHECKED |
| 141 | final 515 us vs old 4674 at 16384 (clean tree), scores 217 softmax 23 output 281 | T 16384 us/call old 4674.04 split 515.26 | scores 216.56 softmax 22.64 out 280.76 | exchange/receipts/q4x-serve16k/boss/g1-clean.txt:17 | CHECKED |
| 142 | wins from 512 (70 vs 103) | T 512 us/call old 103.34 split 69.99 | exchange/receipts/q4x-serve16k/boss/g1-clean.txt:12 | CHECKED |
| 143 | loses at 256 (64 vs 51) | T 256 us/call old 50.93 split 63.63 | exchange/receipts/q4x-serve16k/boss/g1-clean.txt:11 | CHECKED |
| 144 | default threshold 512 | from Q4X_ATTSPLIT tokens (default 512, 0 = old path) | commit ba3594c body line 4 | CHECKED |
| 145 | short context 20.006 vs 20.041 | 20.006 vs 20.041 ms/token, 1.0017 | exchange/lane-q4x-serve16k-report.md:44 | CHECKED |
| 146 | byte test: 0 of 6144 at every one of 9 lengths 1 to 16384 | T 1 ... T 16384: 0 of 6144 | exchange/receipts/q4x-serve16k/boss/g1-clean.txt:9 | CHECKED |
| 147 | lane run G4: 77.90 to 27.42, ratio 0.3520, spread 0.6 to 1.2% | A median 77.901; B median 27.424; B/A 0.3520 | exchange/receipts/q4x-serve16k/item3/g4-16k-context-attsplit0-vs-512.txt:11 | CHECKED |
| 148 | lane run G4 spread 0.6 to 1.2% | per-run spread %: A1 0.6 B1 1.2 B2 1.1 A2 0.6 | exchange/receipts/q4x-serve16k/item3/g4-16k-context-attsplit0-vs-512.txt:12 | CHECKED |
| 149 | two 16384-token prompts, 64 decoded ids, A B B A | ids 16384 x2; ng=64; order A B B A | exchange/receipts/q4x-serve16k/item3/g4-16k-context-attsplit0-vs-512.txt:2 | CHECKED |
| 150 | clean-tree rerun: 77.28 to 27.42, 0.3549 | A median 77.276; B median 27.424; B/A 0.3549 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:9 | CHECKED |
| 151 | clean-tree rerun spread 0.2 to 1.3% | A1 0.2 B1 1.3 B2 1.2 A2 0.6 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:10 | CHECKED |
| 152 | dirty=0, rebuilt engine | commit 357a107 dirty=0 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:1 | CHECKED |
| 153 | ids equal on both prompts across all four runs (lane run) | IDENTITY PASS: 2 of 2 | exchange/receipts/q4x-serve16k/item3/g4-16k-context-attsplit0-vs-512.txt:10 | CHECKED |
| 154 | HTTP 16000-token generation 48.1 to 20.2 ms/token | 48.1 -> 20.2 ms/token mean | exchange/lane-q4x-serve16k-report.md:2 | CHECKED |
| 155 | prediction frozen: B 33 to 45, ratio 0.40 to 0.55 | G4 B 33 to 45 ms/token, B/A 0.40 to 0.55 | exchange/lane-q4x-serve16k-report.md:43 | CHECKED |
| 156 | prediction frozen before the run | prereg(q4x-serve16k): split decode attention, gates and bands frozen before any timed run | commit a27134c body line 1 | CHECKED |
| 157 | attention fell from 54.7 to about 6; other kernels about 21 not 31 | attention 54.7 -> about 6 ms, other kernels about 21 ms, not 31 | exchange/lane-q4x-serve16k-report.md:43 | CHECKED |
| 158 | reference = llama-server greedy; control = CPU backend teacher-forced on REF ids; ours teacher-forced | REF : llama-server (-ngl 99 --cpu-moe) greedy ... CTRL: llama-server CPU (-ngl 0) teacher-forced on REF ids | bench/q4x-gate.sh:4 | CHECKED |
| 159 | bar: ours >= ctrl - 2pp | bar ours >= ctrl - 2pp | exchange/receipts/q4x-strata/r1-gate-20x32-B.txt:41 | CHECKED |
| 160 | 1 token in 90 (derived from 98.91%) | 100 - 98.91 = 1.09% = 1 in 92 = 91.743 | arithmetic | DERIVED, recomputed |
| 161 | bar frozen before the runs | prereg(q4x-serve16k): freeze the 16K agreement bar, control and predictions before the first 16K gate run | commit 8e91953 body line 1 | CHECKED |
| 162 | arm parameters read back from the running process (attsplit 0 / 512) | read-back A1 'Q4X_ATTSPLIT=0': q4x: attsplit 0 | ... | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:4 | CHECKED |
| 163 | engine hash printed | sha256 b1abadeba69cd376 | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:2 | CHECKED |
| 164 | PASS word next to the number | job PASS | exchange/receipts/q4x-serve16k/boss/g4-clean.txt:11 | CHECKED |
| 165 | engine prints its own gen ms/token | print("gen ms/token", ...) | serve/q4x.mojo:1893 | CHECKED |
| 166 | A/B script reads gen ms/token from the engine log | grep '^gen ms/token' ... | bench/q4x-ab.sh:38 | CHECKED |
| 167 | second instrument: kernel busy 17.83 to 14.18 (rocprofv3) | kernel busy ms/token 17.83 -> 14.18 | exchange/lane-Q4X-R3B-report.md:12 | CHECKED |
| 168 | the floor: min16k refuses a launch under 16384 tmax / 16000 tokens | min16k "${Q4X_TMAX:-8192}" 16000 | bench/q4x-gate.sh:13 | CHECKED |
| 169 | HTTP: p02 16000 ids equal stdin ids, text equals detokenized ids, cancel at 148 | p01 511 and p02 16000 ids equal ... cancel at 148 ids | docs/BASELINE.md:656 | CHECKED |
| 170 | 16K gate: two prompts of 16384 tokens | Q4X_PROMPT_TOK=16384 ... NP=2 | exchange/receipts/q4x-serve16k/item2/arm.txt:2 | CHECKED |
| 171 | 16K gate: ours 96.88%, control 96.88% | MEAN ours 96.88% ctrl 96.88% | exchange/receipts/q4x-serve16k/item2/scorer.txt:6 | CHECKED |
| 172 | self-control 32 of 32 on both prompts | self-control ... PASS: 32 of 32 ids | exchange/receipts/q4x-serve16k/item2/scorer.txt:3 | CHECKED |
| 173 | self-control a-capabilities 32 of 32 | self-control a-capabilities PASS: 32 of 32 ids | exchange/receipts/q4x-serve16k/item2/scorer.txt:1 | CHECKED |
| 174 | frozen band 97 to 100%, miss by 0.12 pp, one token 3.1 pp | OURS 97 to 100% | 96.88%: MISS by 0.12 pp (one token is 3.1 pp ...) | exchange/lane-q4x-serve16k-report.md:26 | CHECKED |
| 175 | GTT peaks 15.2 and 4.2 GB in 2 of 6 chunked 16K runs, 7 s, no throughput change | GTT transient peaks of 15.2 and 4.2 GB in 2 of 6 chunked 16K runs (7 s, no throughput change, cause not found) | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 176 | peaks in receipt | peak_gtt_gb 15.22 / 4.15 | exchange/receipts/q4x-serve16k/item2/mem.txt:2 | CHECKED |
| 177 | one-forward 16640: GTT 12.3 / 16.4 GB, one GPU fault in 3 runs | GTT 12.3 / 16.4 GB, one GPU memory fault in 3 runs | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 178 | 16K requires Q4X_CHUNK=8192 | so 16K requires `Q4X_CHUNK=8192` | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 179 | peak VRAM 23.4 to 23.5 GiB of 24 (chunked; 23.41 to 23.46 rounded) | chunked 23.41 to 23.46 GB | exchange/lane-q4x-serve16k-report.md:29 | CHECKED |
| 180 | 16K agreement gate and A/B use 2 prompts, not 20 | The 16K A/B is 2 prompts, not 20 | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 181 | 20-prompt medians are at short context | the 20-prompt medians are at short context | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 182 | HTTP greedy only: sampling, penalties, logprobs answer an error line | Sampling, penalties, logprobs, hidden, embed and state_save/load answer an error line | exchange/lane-q4x-serve16k-report.md:17 | CHECKED |
| 183 | HTTP gate compares stdin and HTTP runs of the same binary | compares the stdin and HTTP runs of the SAME binary | exchange/lane-q4x-serve16k-report.md:4 | CHECKED |
| 184 | warm list static, one trace, other domains not measured, gate prompts short | The warm list is static (one trace) ... hit rate on other domains is not measured | exchange/lane-Q4X-R3A-report.md:52 | CHECKED |
| 185 | prefill 123 s on one prompt, 7.5 ms/token | b-q4x-source 130.31 s ... ms/token 7.526 ms 123306 | exchange/receipts/q4x-serve16k/item2/scorer.txt:2 | CHECKED |
| 186 | prefill 5.1 to 8.4 ms/token across runs | Prefill 5.1 to 8.4 ms/token for 16384 tokens | exchange/lane-q4x-serve16k-report.md:32 | CHECKED |
| 187 | 123 seconds (derived from 123306 ms) | 123306 ms / 1000 = 123.306 | arithmetic | DERIVED, recomputed |
