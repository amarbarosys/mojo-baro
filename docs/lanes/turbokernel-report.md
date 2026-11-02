# Lane turbokernel: decode kernel for Qwen3.8-27B Turbo (qwen35, Q4_K_M, MTP)

Brief `.work/briefs/turbokernel.md`. Branch `lane-turbokernel`, worktree `mojo-baro-lanes/turbokernel`, Mojo 1.2.0 (main `.venv`).
Model `~/Models/qwen3.8-27b-turbo-fcf-mtp-q4_K_M/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf`
(arch qwen35, 866 tensors). Bake of the same file by lane turbobake: `...-BARO-c71dbdc.gguf`, `tools/baro verify` PASS 64/64 on
2026-11-02 (its run env `BARO_MEGA=1 BARO_SPEC=1 BARO_EMBD_HOST=1`, pack flag `--q4`).

## 0. Shape and roofline (from the pack index, element counts)

| constant | value | source |
|---|---|---|
| H | 5120 | `-D BARO_H=5120` (bake build line) |
| layers | 64 = 48 SSM + 16 attention (every 4th) | `-D BARO_N_LAYERS=64` |
| NQH / NKVH / HD | 24 / 4 / 256, ATT = 6144 | `-D BARO_NQH=24` |
| NH_V / SSTATE | 48 / 128, INNER = 6144, conv rows 10240 (16 K heads + 48 V heads) | `-D BARO_SSM_NH_V=48`, `attn_qkv` 5120 x 10240 |
| FFN | 17408 | `-D BARO_FFN=17408` |
| VOCAB | 248320 | `kernels/mega.mojo` |

Kinds in the K-quant trunk (`engine-pack --kq`): SSM layer `attn_qkv` Q6_K, `attn_gate` (z) Q4_K, `ssm_out` Q4_K, `ffn_gate`/`ffn_up` Q4_K,
`ffn_down` Q6_K; attention layer `attn_q` (q + gate, 5120 x 12288) Q4_K, `attn_k` Q4_K, `attn_v` Q6_K, `attn_output` Q4_K; `output.weight`
q8 (converted), `token_embd` bf16. Pack 18.24 GB (q4 pack of the bake: 17.20 GB).

Bytes per decode token on the kq trunk (Q4_K 0.5625 B/elem, Q6_K 0.8203, q8 1.0625):
48 SSM layers x 251.8 MB + 16 attention layers x 233.7 MB + head 1.35 GB = **17.2 GB**, floor 17.9 ms = **55.8 tok/s at 960 GB/s**;
at the mature-runtime 80% of peak, 44.6 tok/s. The brief's "about 45 tok/s" is already there, so the m = 1 pool is at most about 1.25x
and the speculative window (k = 2 MTP, 3 rows per step reading the weights once) is the larger lever. Measured in step 1.

## 1. Clean baseline (step 1), engine `.work/turbokernel/engine-81a50f7` sha 4aa840f42faf0fba, tree 81a50f7

Build: `.work/turbokernel/build-engine.sh` = the bake's line (`-D BARO_MODEL=qwen35 -D BARO_H=5120 -D BARO_N_LAYERS=64 -D BARO_NQH=24
-D BARO_FFN=17408 -D BARO_SSM_NH_V=48 -D BARO_YARN=0 -D BARO_SEQ_CAP=1 -D BARO_SLOTS=4 -D BARO_DOT_UNROLL=2`), Mojo 1.2.0 (2016d0cd).
Packs: q4 = the bake's pack `~/.cache/baro/qwen35-eec459db896e8bc6/packs/bc7a6cf2...` (17.20 GB, `--q4`, pack-fit headroom 5.6 GB at
TMAX 16384); kq = `.work/turbokernel/pack-kq` (`engine-pack --kq` from the lane tree, 18.24 GB, headroom 3.7 GB).
Harness `bench/turbo-base.sh` (resident arms, `bench/ab-resident.sh`, 20 mtp-prompts, 64 tokens, f32 KV, TMAX 16384 read back,
`BARO_MEGA` / `BARO_SPEC` / pack kind / fail word read back per arm, spec per done line). Host load during the arms was 6 to 9
(other lanes' processes, outside the gpu room): recorded per arm as `load_max`, the launch path (one host enqueue per kernel) is
the arm it can hurt.

| job | pack | spec | launch median (min / max) | mega median (min / max) | mega / launch | ids mega = launch | receipt |
|---|---|---|---|---|---|---|---|
| mvzd0p8262qx | q4 | off | 38.15 (31.09 cold p01 / 38.83) | 44.40 (40.65 cold p01 / 44.96) | 1.164 | 18/20 (p03 token 24, p08 token 49 differ) | `.work/turbokernel/base-q4-spec0/` |

The two identity misses are the prompts the OrcaSAQ-27B sessions already flagged as near-tie prompts (p03, p06, p08, p09, p17 vary
between binaries on that shape while a repeated binary agrees with itself). A same-arm repeat (`turbo-det`, mega twice on p01/p03/p08)
tells run-to-run noise from a path difference; result below.
| mvzd4al2dgu9 | q4 | on (k 2) | 62.38 (48.57 / 77.71) | 62.88 (51.13 / 76.99) | 1.008 | 18/20 (p03, p08) | `.work/turbokernel/base-q4-spec1/`; drafted 1073 accepted 731 (launch), 1063 / 737 (mega): 68% |

Same-arm repeat `.work/turbokernel/det-q4-mega/` (megakernel twice, same binary, env differs only in a dummy variable, p01/p03/p08):
p03-story ids DIFFER between the two runs, p01 and p08 equal. So the 27B shape has a run-to-run nondeterminism on near-tie prompts
(the OrcaSAQ-27B sessions saw p03, p06, p08, p09, p17 vary; the 9B never does). Consequence for this lane: the prompt-level identity
gate is read on the stable prompts and backed by a same-arm control; the kernel-level byte test is the strict check. The cause (a
read of memory nobody wrote at this shape is the standing hypothesis) is a separate concern, flagged here, not hunted in this lane.

Spec arithmetic (q4, k = 2): 62.9 tok/s at 1.68 tokens per step (731 / 1073 accepted + 1) = 37.4 steps/s = 26.7 ms per step for a
3-row window plus the draft head, against 22.5 ms for one m = 1 megakernel token (44.4 tok/s) and a 15.3 ms byte floor
(14.66 GB of weights after the host-side embedding). The window step is at 1.75x the byte floor, the m = 1 token at 1.47x.
| mvzd4al2dgu9 (3rd job) | kq | off | 34.42 (spread 25%, cold p01) | 34.47 (33.5 / 35.0) | 1.002 | 17/20 (p07, p09, p17) | `.work/turbokernel/base-kq-spec0/`; 62% of the kq byte floor on both paths |
| 4th job | kq | on | VOID | VOID | - | - | engine refuses: `kq pack: the MTP draft reads q4/q8 only; set BARO_SPEC=0` (`base-kq-spec1/launch.log`) |

Winner of step 1: **q4 pack + spec, 62.9 tok/s**, every step of it on the launch path at m = 3 (k = 2 drafts + 1) plus two draft-head
passes per window; the m = 1 megakernel is not on that path (`use_mega` needs m == 1 and no window). Second: q4 mega no-spec 44.4.
The kq trunk is 22% slower than the q4 pack at m = 1 (more bytes: Q6_K rows for qkv/down/v plus q8 head) and has no spec, so the
kq megakernel regression (BASELINE 87.9 vs 98.3 on the 9B) is not the lane's lever on this model: both kq paths read 34.4 here.

Host-side split, one prompt p01, q4 pack (`.work/turbokernel/prof-q4/`, receipts not claims; `BARO_PROFILE=1` syncs inflate the
window numbers, ratios are what to read):

| path | per m = 1 token (mega, `BARO_PROFILE=5`, last token) | per 3-row window (spec, `BARO_PROFILE=1`, 24 windows) | window / token |
|---|---|---|---|
| ssm sub-blocks | 6.67 ms (byte floor 3.25) | 14.1 ms | 2.1x |
| attn sub-blocks | 1.81 ms (floor 0.98) | 5.8 ms | 3.2x |
| ffn | 13.69 ms (floor 10.0) | 23.9 ms | 1.75x |
| head | 0.81 ms (floor 0.74) | 1.4 ms | 1.7x |
| MTP process + draft | - | 3.5 ms (`BARO_PROFILE=3`: draft head GEMM 2.05, layer 1.33, argmax 0.48 per window) | - |
| total | 23.0 ms | about 27 ms per window at 2.67 tokens per window on p01 | |

Reading: the spec window is row-scaling-bound (P5 names 1.25x at m = 4 the defect line; here 1.75x to 3.2x at m = 3 against a byte
floor that does not move with m). The specialized kernel target is the m = 3 window on this shape, FFN first (55% of the window).

Correction to the spec arithmetic above: tokens per window = 1 + 2 x acceptance = 2.36 (not 1.68), so 62.9 tok/s is 26.6 windows/s =
**37.5 ms per 3-row window** against 22.5 ms per m = 1 megakernel token (1.67x) and a 15.3 ms byte floor.

## 2. Profile (step 2): kernel trace and SQTT of the winning path

Kernel trace (`rocprofv3 --kernel-trace`, resident run, p01, 200 tokens, k = 2, 56.7 tok/s under the tracer, `.work/turbokernel/ktrace-spec/`,
`wavewait rank`): 110176 dispatches, 63 kernels, kernels busy 3071 ms of a 4533 ms span; 80 windows, so about 36 ms of kernels and 8 ms of
gaps per window (tracer included). Instances mapped by grid size (q4rowb grid = 32 N threads):

| kernel (q4 pack, launch path) | shape N x K | per window | avg us | MB | GB/s | VGPR (isa-receipt) |
|---|---|---|---|---|---|---|
| `q4rowb[2,3]` FFN gate, up | 17408 x 5120 | 2 x 64 | 87.8 | 50.1 | 571 | 126 |
| `q4rowb[2,3]` FFN down | 5120 x 17408 | 64 | 90.9 | 50.1 | 551 | 126 |
| `q4rowb[2,3]` ssm_out / attn_output | 5120 x 6144 | 64 | 44.5 | 17.7 | 398 | 126 |
| `q4rowb[2,3]` ssm qkv | 10240 x 5120 | 48 | 56.5 | 29.5 | 522 | |
| `q4rowb[2,3]` ssm z | 6144 x 5120 | 48 | 38.8 | 17.7 | 456 | |
| `q4rowb[2,3]` attn q | 12288 x 5120 | 16 | 65.6 | 35.4 | 540 | |
| head, verify (m = 3) | 248320 x 5120 | 1.65 | 1054 | 715 | 678 | 126 |
| head, draft (m = 1) | 248320 x 5120 | 1.16 | 803 | 715 | 890 | 95 |
| draft layer FFN gate/up (m = 1) | 17408 x 5120 | 4.8 | 109.8 | 50.1 | 456 | 142 |
| rmsnorm_cast | | 140 | 9.4 | | | |
| ssm_delta_step | | 48 | 27.0 | | | |

One `q4rowb` dispatch of 123 ms (N = 5120, prefill, 14 siblings at 72 us) is a stall outlier, excluded.

SQTT (`bench/turbo-att.sh`, wavewait `lane-spillcost` 3239982, JSON in the primary checkout `.work/kfacts/ww/turbo27-*.json`):

| dispatch | waves traced | vmcnt wait | VALU | LDS | barrier | spill | hot loop |
|---|---|---|---|---|---|---|---|
| megakernel m = 1, dispatch 3789 (token 12) | 4 | 49.1% | 23.5% | 5.5% | 11.2% | 0.1% | three q4 dot loops 16 + 16 + 14%, all mem, ~900-cycle waits |
| FFN gate m = 3 `q4rowb[2,3]` | 88 | 69.4% | 23.7% | 0.3% | 0 | 0 | one loop 67%, 601 instructions, seven vmcnt waits per iteration of 760 to 1580 cycles |
| FFN down m = 3 | 26 | (tables in `.work/turbokernel/att-ffn3/`) | | | | 0 | |
| out m = 3 | 28 | | | | | 0 | |

Limiter named with numbers: the window GEMV is latency-bound at 4 waves per SIMD (126 VGPRs) with 32 B of weights per lane in flight
(UNROLL 2) and six A-row loads per iteration each exposing an L2-class latency. Across the instances in the trace, GB/s follows waves per
SIMD: head m = 1 at 95 VGPRs 890 GB/s, gate m = 3 at 126 VGPRs 571, draft gate m = 1 at 142 VGPRs 456. FMA count is not the bound
(VALU 24%).

## 3. Frozen predictions (step 3), before `bench/bench_turbo_rows.mojo` runs

Instrument: `bench/bench_turbo_rows.mojo`, the real 27B q4 pack's `blk.0..7.ffn_gate` (17408 x 5120) and `ffn_down` (5120 x 17408), 8 tensors
rotated (400 MB per shape, above 2 x the 96 MB Infinity Cache), 3 warm passes, 11 rounds of 8 launches, median us, fp64 host check of the
m = 3 FULL arm against dequantized weights on tensor 0. Arms: `q4rowb[2,MR]` FULL at MR 1, 2, 3, 4 (the P5 row-scaling receipt);
MR 3 NOTRAFFIC (every row reads A row 0, same loads, same FMAs); MR 3 NOFMA (rows 1 and 2 load A but do not accumulate);
`q4rowb[4,3]` and `q4rowb[8,3]` (depth, the real kernel at UNROLL 4 and 8, bit-identical by construction).

| id | prediction | if it misses |
|---|---|---|
| F1 | gate FULL m = 3 85-95 us, m = 1 95-115 us (the m = 1 instance has more VGPRs): ratio m3/m1 0.8-1.0 | ratio > 1.15: the m = 3 cost is row work after all; re-read the per-row loads |
| F2 | NOTRAFFIC m = 3 within 5% of FULL m = 3 | NOTRAFFIC >= 15% faster: the A footprint (30 KB per wave, L0 misses) is the limiter and A goes to LDS in the kernel |
| F3 | NOFMA m = 3 within 5% of FULL m = 3 | NOFMA >= 15% faster: VALU-bound, the lever is the dot arithmetic, not depth |
| F4 | UNROLL 4 at m = 3 is 10-25% faster than UNROLL 2 while VGPR <= 128; UNROLL 8 spills or drops to 3 waves and gives back part of it | UNROLL 4 not faster with VGPR <= 128: bytes in flight is not the limiter; stop and re-profile |
| F5 | down shape (640 blocks, A 104 KB per wave): FULL m = 3 85-95 us; NOTRAFFIC 10-25% faster (bigger A footprint) | |

Kernel design rule, frozen: the specialized kernel keeps `q4_dot_blocks`' per-lane block order and fma chain (bit-identical to the m = 1
kernel by construction) and changes only what the arms above prove: depth of weight loads in flight, where A is read from, comptime N / K.
