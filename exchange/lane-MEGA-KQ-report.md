# mega-kq-fix report (2026-10-26, lane `lane-mega-kq`, fable)

Brief: `.work/briefs/mega-kq-fix.md`. Goal: `BARO_MEGA=1` decode on the Ornith Q4_K_M kq pack >= the launch
path (96.7 tok/s, 20-prompt median), ids equal 20/20, every kq row dot in `kq_lane_part`'s element order.

## Result: goal met

`bench/mega-kq-check.sh .work/kq/engine-mega11 .work/ornith-stint/pack-kq .work/kq/mega11-check` (one gpu-wait job,
20 prompts, launch and mega interleaved): **ids equal 20/20, PASS M; mega median 99.55 tok/s, launch median 96.87,
ratio 1.028x**; every mega prompt >= 98.99, launch max 98.11 (`.work/kq/mega11-check.out`). Started at 0.586x.

| engine | change | p01 tok/s | 20-prompt median mega / launch (same job) | identity |
|---|---|---|---|---|
| engine-mega (257a33e) | KQ wiring | 56.6 | 56.65 / 96.73 = 0.586x | 20/20 PASS |
| engine-mega6 | mega4+5+6 (loads first, 2 sb, fused gate+up) | 82.3 | not run | p01-03 ids = launch |
| engine-mega7-d2 | `kq_lane_part_ld[D]`, D=2 explicit (Array-based) | 91.2 | not run | p01-03 ids = launch |
| engine-mega8 | + two rows per wave in every single-weight kq phase | 95.4 | 95.57 / 96.61 = 0.989x | 20/20 PASS |
| engine-mega9 | pair code under `comptime if KQ` | 95.7 | not run | p01/p03 ids = launch |
| engine-mega10 | + rms folded into per-block LDS (64 grid barriers gone), scalar stage | 94.5 | not run | p01-03 ids = launch |
| engine-mega11 (4661cb3) | stage vectorized (`vectorize[1, 16]`, one 32-byte LDS store per thread) | 99.6 | **99.55 / 96.87 = 1.028x** | **20/20 PASS** |
| engine-mega12 | mega11 + `RELOAD=True` (chunked delta) for the kq instance | 55.1 / 88.6 | not run, rejected | p01/p03 ids = launch |

mega11 is the engine: `-D BARO_KQ_D=2` default, `RELOAD=False` for the kq instance (registry unchanged).

## Diagnosis that drove the levers

wavewait on engine-mega6 (`.work/kq/att6`, 0 mismatches in the hot loop, 62 unaligned packets elsewhere):
the hottest loop (512 instructions, 12 loads, 168 iterations traced) spends ~1500 cycles per iteration in
five `s_waitcnt vmcnt` stalls (516 + 288 + 244 + 76 + 376) and ~500 issuing. The megakernel runs 4 waves per
SIMD at 256 VGPR, so the bytes a wave keeps in flight set its bandwidth:

| phase, p01 | bytes in flight per wave | GB/s |
|---|---|---|
| SSM qkv/z, one weight, 2 superblocks (mega6) | 288 B | 314 |
| FFN gate+up fused, 2 weights x 1 sb-pair (mega6) | 576 B | 550 |
| gate+up, D=2 (mega7-d2) | 1152 B | 660 |
| qkv/z pairs, D=2 (mega8) | 1152 B | 445 (incl. barrier) |
| head pairs, D=2 (mega8) | 1152 B | 731 |

Depth sweep (one lever, same source, `-D BARO_KQ_D`): d1 pairs 84.0, d2 pairs 95.4, d3 pairs 90.2, d4 single
86.8 tok/s. Spills of the kq instance: d2 279-294, d3 332-367, d4 383 (q8 instance 99, q4 10 in every build).
Depth 2 is the register-budget optimum; past it the spills eat the gain.

## Per-phase (p01, last token, us)

| phase | mega6 | mega7-d2 | mega8 | mega10 | mega11 | mega12 |
|---|---|---|---|---|---|---|
| ssm total | 3546 | 3337 | 3134 | 3341 | 3089 | |
| ssm rms (12>1) | 99 | 107 | 107 | 177 | 92 | 91 |
| ssm qkv+z (1>2) | 2150 | 1779 | 1530 | 1521 | 1486 | 1623 |
| ssm delta (4>5) | 468 | 671 | 694 | 808 | 702 | 261 |
| ssm out (13>14) | 577 | 498 | 484 | 510 | 479 | 615 |
| attn total | 1019 | 1026 | 736 | 752 | 709 | |
| ffn rms (7>8) | 137 | 140 | 143 | 220 | 121 | 110 |
| ffn gate_up (8>9) | 3296 | 2742 | 2977 | 2794 | 2823 | 3962 |
| ffn down (15>11) | 2433 | 2347 | 2119 | 2070 | 2060 | 2397 |
| head | 1286 | 1422 | 1140 | 1124 | 1146 | |
| total | 11753 | 11038 | 10278 | 10344 | 9981 | |

mega10 -> mega11 is the same fold with a vectorized stage: a scalar 16-iteration store loop (one global
round trip each) cost more than the 64 grid barriers it removed. mega12's chunked delta is the fastest
delta seen (261 us) but the allocator re-rolled gate_up (+1140 us): rejected, documented for the next round.

The delta scan (untouched code) re-rolled 468 -> 671 -> 694 -> 808 -> 702 us as the kq loops changed:
the register allocator reacts to the whole kernel (persistent-kernel-gfx11 skill, 2026-09-08 note). Same for
gate_up 2742 -> 2977 -> 2794 -> 2823. The lottery is worth ~3% of the token and is the open item.

## Identity

- `bench/mega-kq-check.sh engine-mega11 pack-kq .work/kq/mega11-check`: ids equal 20/20, PASS M (and mega8 before it).
- Every probe prints the GENERATED md5; mega6..mega9 equal the launch path on p01/p02/p03.
- The order rule holds by construction: `kq_sb_fma` is `kq_lane_part`'s per-element fma pair, applied in
  superblock order b, b+2, ... per lane; pairs and the fused gate+up only interleave loads of other rows.

## Commits (lane-mega-kq, on top of 7372f18, no attribution lines)

- e5715f0 `bench: one-prompt megakernel K-quant probe with read-backs` (bench/mega-kq-probe.sh)
- 4661cb3 `perf(mega): K-quant rows with 2 superblocks and 2 rows in flight, rms staged in LDS`
  (kernels/gemv_kq.mojo, kernels/mega.mojo). The three levers live in the same functions, so one commit
  with the three steps and their numbers in the body; the brief's "per concern" is kept in the body.
- 2345b04 + 1 wording fix `docs(baseline): megakernel on K-quant packs` (docs/BASELINE.md). Nothing merged to main; Brain d8843511 (note, board card, skills).

## q8 / q4 instances

ISA receipt (`tools/isa-receipt.py`, `isa-loops`): q8 instance 99 spills / q4 10 in every build; hot-loop
stats byte-equal to mega4. The q8 instance's prologue differs by 94 normalized lines from mega6 onward (the
`paired` local around each row loop); loops unchanged. The Ornith q8 pack is no longer on disk
(the Ornith q8 pack was deleted in the 2026-10-26 housekeeping, only its log is left), so no q8 timing control was run.

## wavewait numbers

- mega6: capture `.work/kq/att6/run`, `causes.txt`, `loops.txt`: 34 loops, spin 0%, top loop 27% mem.
- mega11: capture `.work/kq/att11/run`, `loops.txt`, `causes-full.txt`. The walk desyncs on this build (57
  unaligned packets, 25.7 G cycles "outside every loop"), so the cause percentages are void; the per-loop rows
  still read: hot loop 928 instructions, 80 iterations over 4 waves, 59% of its 526 k cycles in six
  `s_waitcnt vmcnt` (926 + 78 + 1000 + 920 + 52 + 899 per iteration). Both captures are the engine's first
  dispatch at cold clocks, so cycles are not comparable across builds; the gate is the verdict.

## Open / next

- Delta-scan allocator lottery (~3%): `RELOAD=True` for the kq instance gives 261 us but re-rolls gate_up;
  a smaller ld2 live set (e.g. x kept as bf16 until the fma) might let both fit.
- q8 timing control on a q8 pack (prologue drift only; loops and spills unchanged).
- The same two levers (bytes in flight, two rows per wave) are untried on the q8 megakernel instance
  (persistent-kernel skill said "register-infeasible" for q8; the kq result says re-measure).
- Skills updated: inference-kernels §10, persistent-kernel-gfx11, wavewait (Brain, committed with the note).

## Bug sweep (after the gate, on request)

Reviewed: the lane diff vs 7372f18 (gemv_kq.mojo, mega.mojo, the probe script) and the pack loader /
megakernel selection around it. Fixed in one commit on `lane-mega-kq` (after dc598ed):

1. `stage_rms_kq` asserted `H % 4096 == 0`: build break for any profile with another H while the kq instance
   compiles (qwen35moe H 2048, the 4B profile). Now `H % 16 == 0`. Code objects of all three megakernel
   instances byte-equal before and after (isa-mega13 vs isa-mega11), so no re-gate needed.
2. `mega_body` asserts `MR == 1` under KQ (the row pairs and the LDS stage read row 0; only `row_dot_a` had
   the assert).
3. Latent, pre-existing: `engine-pack --kq` stores non-K-quant 2D weights as q8, the engine picked the kq
   megakernel from one tensor's kind, and the kernel decodes a kind-0 weight as Q4_K (silent garbage on a
   Q5_K_M or mixed file). Guard: `Pack.kq_mixed` -> "kq pack carries q8 trunk weights: BARO_MEGA forced off",
   launch path instead. Verified as a no-op on the kq pack (no message, BARO_MEGA True, 99.4 / 98.8 tok/s vs
   mega11 99.2 interleaved, ids equal). The mixed branch is UNVERIFIED: no same-architecture mixed gguf on
   disk, and a relabeled index fails the loader's size check before the guard runs.
4. Docstring rewrap in `kq_lane_part_ld`.

Reviewed and clean: superblock decode / x offsets vs `q4k_s16` and `q6k_s16`, the depth loop and its odd tail,
pair conditions per weight range, head argmax tie order across a pair, the LDS hazard between the stage and
its readers (a grid barrier separates every reader loop from the next stage), the probe script's `set -e`.

## Driver checks before merge
- q4 regression, `bench/kq-check.sh` old main engine a3b03a30 vs engine-mega11 419bcb5c, on .work/e11b-qwythos-pack: ids equal 20/20 (PASS R). Median tok/s: mega on 147.46 old vs 147.56 new; BARO_MEGA=0 98.39 vs 98.89.
- q8 megakernel instance: no timing control (the Ornith q8 pack was deleted); loops and spills unchanged. UNVERIFIED for speed.
- `bench/preflight.sh` PASS d858d9c42ce4, after the settings-template + KERNELS.md fix.
- `./run-tests.sh` (gpu-wait, lane tree): exit 1. One failure, KATT head-dimension parity on the Spark attention path (HD 64/128/256: "FAIL: 19392 violations", bf16-exact ~0.50). The lane changes no file on that path (diff: gemv_kq, mega, engine, harness, registry, window). The merge base is main 554e20c, so the failure is on main too, from the Spark lane. Every other test passes (receipt exchange/receipts/mega-kq/run-tests.log.txt).
