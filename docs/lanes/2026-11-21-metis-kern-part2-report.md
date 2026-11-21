# Metis kernels: report, part 2 of the brief (lane-metis-kern, 2026-11-21)

**Result.** K1 landed: the trainer's flash forward and dq kernels are 22 to 24% and 17% faster per launch, with
parameters byte-equal to main's trainer. The plan's goal for flash (30 to about 18 ms per update) is not reached:
flash time under the profiler went from 35.1 to 30.2 ms per update (-14%). K2 (spark decode megakernel): the baseline
and the design are done and the kernel file is written; it has not been built or run. See "K2" for the exact state.

## Trainer for the next Metis run

```
cd /home/mario/Projects/mojo/mojo-baro/.work/lanes/metis-kern        # branch lane-metis-kern, commit c0d969f or later
./.venv/bin/mojo build miniagi/latent/run.mojo -D LAT_D=1024 -D LAT_H=16 -D LAT_L=5 -D LAT_FF=2816 -D LAT_V=8192 \
  -D LAT_EC=2048 -D LAT_OPT=7864319 -D LAT_S=2048 -D LAT_QKN=1 -I miniagi/latent -I miniagi/train -I kernels -o OUT
```

`LAT_S=4096` for the S4096 chunks. `LAT_FX` (masked-tile skip, part 1) and `LAT_FY` (part 2) are at their defaults
(1 and 11); `-D LAT_FY=0` gives the part 1 kernels. Built and checked binaries (same command, `.work/mk/build3.sh`):

| binary | LAT_S | sha256 (first 16) | check |
|---|---|---|---|
| `/home/mario/Projects/mojo/mojo-baro/.work/lanes/metis-kern/.work/mk/bin/q2048k1` | 2048 | d19f39433cf8f28c | params.f32 byte-equal to the base arm, 2 updates, b8 |
| `/home/mario/Projects/mojo/mojo-baro/.work/lanes/metis-kern/.work/mk/bin/q4096k1` | 4096 | 7de54ad882338047 | params.f32 byte-equal to `LAT_FY=0` at S4096, 2 updates, b4 |

Use with `miniagi/latent/metis-train.sh`: `BIN=<path> SEQ=2048` (or 4096). The vocabulary size is a build constant
(`LAT_V=8192`); a tokenizer of another size needs a rebuild. `.work/` is not storage: rebuild from the command if the
files are gone.

## K1: training attention kernels (7900 XTX, S2048 b8, 16,384 ids per update, LACT Training-Metis, never changed)

### Part 1 counted LDS instructions from the source and missed a third of them

Part 1 counted 122 LDS instructions per key tile in `flash_fwd8_k`. The ISA has 186: the row max and the row sum
(`warp.shuffle_xor`) compile to 64 `ds_bpermute_b32` per tile, each through the LDS crossbar with a `lgkmcnt` wait.
Instruction classes are counted from the ISA dump (`tools/isa-receipt.py --dump`), not from the source.

### The change (commit c0d969f, switch `LAT_FY`, default 11)

`flash_fwd8t_k` and `flash_dq8t_k` compute the scores transposed: keys in the accumulator rows, the query row in the
lane. Then:
- row max and row sum are VALU on the 8 accumulator registers plus one `v_permlanex16_b32` per value for the other half
  wave (a register move, no LDS);
- the accumulator becomes the next product's WMMA operand in registers (`_pack16`: cast, shift the own half into place,
  OR with the permlanex16 of itself). The P tile and the dS tile in LDS are gone;
- O is accumulated transposed (rows = head columns), so the online-softmax rescale is a per-lane scalar;
- a tile thread takes 2 adjacent rows x 8 columns, so the transposed tile copy is 8 4-byte stores, not 16 of 2 bytes.

Every sum keeps the old order (the row-sum tree is rebuilt pair by pair), so the gate is bytes, not a tolerance.

| per key tile, ISA | fwd old | fwd new | dq old | dq new | dkv old | dkv8t (not landed) |
|---|---|---|---|---|---|---|
| LDS-class instructions | 186 | 74 | 152 | 108 | 244 | 148 |
| VGPR | 202 | 191 | 213 | 176 | 229 | 252 |
| LDS bytes | 36,864 | 18,432 | 33,792 | 27,648 | 49,152 | 36,864 |

No spills in any arm (`metis-kern-receipts/p2-isa-receipt.txt`).

### Numbers (rocprofv3 `--kernel-trace --stats`, one gpu-wait job, interleaved arms, mean us per launch)

| arm | flash_fwd8 | flash_dq8 | flash_dkv8 | kernel ms per update | STEADY ms (profiler on) |
|---|---|---|---|---|---|
| b0 (`LAT_FY=0`) | 1848.1 | 2073.3 | 3096.9 | 170.73 | 173.6 |
| z11 (`LAT_FY=11`, landed) | 1441.1 (-22.0%) | 1715.6 (-17.2%) | 2879.7 (same kernel as b0) | 161.05 | 164.0 |
| z15 (`LAT_FY=15`, + dkv8t) | 1398.4 (-24.3%) | 1881.8 (one round 2474) | 3043.4 | 158.32 | 161.2 |

4 rounds x 40 updates per arm (`p2-ab6-summary.txt`, per round `p2-ab6-kernels.tsv`). Forward rounds: b0 1726 to 1960,
z11 1344 to 1618, z15 1238 to 1695. dq rounds: b0 1842 to 2574, z11 1608 to 1816. The same dkv kernel reads 3097 (b0)
and 2880 (z11): that is this job's noise for one kernel, about 7%. STEADY moved 173.6 to 164.0 ms under the profiler;
it was not repeated without the profiler, so the step claim is "about 4 ms of flash time per update by the per-kernel
table", not a STEADY number.

Frozen predictions (`docs/plans/2026-11-21-metis-kern2-prereg.md`, commit 20be7cd): forward -20 to -35%: met. dq -5 to
-15%: the first arm (245 VGPR) measured 0, the landed arm (176 VGPR) -17%. dkv -5 to +5%: met, which is no gain.

### The register count sets how many workgroups a WGP holds, and that decided two arms

wavewait, two captures per kernel, warm dispatch 22, mism 0 (`p2-ww-*.txt`). The traced SIMD runs 84 to 86 waves per
launch. The summed wave cycles are wall time x resident waves, so they show occupancy:

| kernel | VGPR | waves per SIMD (1536 in 24-register steps) | traced cycles | top causes |
|---|---|---|---|---|
| dq8 old | 213 | 7 | 23.8M | LDS issue 29.5%, LDS wait 26.2% |
| dq8t, select pack | 242 | 5 | 16.8M | valu dep 29%, issue 21% |
| dq8t, shift pack (landed) | 176 | 8 | 29.8M | valu dep 34%, lds wait 21%, lds queue 17% |

The first dq8t arm did less work per wave and was not faster: it lost 2 of 7 waves per SIMD. The forward kernel shows
the same step: 193 VGPR measured -17%, 191 VGPR -24 to -32%. The step at 192 registers is worth more than the
instructions saved. Every new arm's VGPR is read against 192 / 216 / 240 before a GPU run.

### One fused backward kernel (brief item 1): not built, the bytes say no

A fused kernel computes S and dP once (69 GFLOP per layer less). One side of the result then crosses blocks: with query
rows per block, dK and dV of a key tile get a part from every query block. Deterministic sums need partial slots or an
owner that reads, adds and writes. Both move the same bytes: 272 (query block, key tile) pairs per head x 32 KB (dK +
dV, f32) x 128 heads = 1.14 GB read and 1.14 GB written per layer at 128-row blocks. At the 730 to 880 GB/s the small
kernels reach, that is about 2.6 ms per layer against about 1.3 ms saved. Storing P and dS (bf16) for the second kernel
is 1.07 GB each way per layer: the same. Atomic adds give no fixed order, and the trainer's two-run identity would
fail. The attention matrix is 1 GB per layer and Q, K are 33 MB: recomputing is the cheap side. My part 1 line "one
backward kernel" did not carry this arithmetic; it is withdrawn. No GPU run stands behind this paragraph.

### Not done in K1

- `flash_dkv8t_k` (in the file, `LAT_FY` bit 4): byte-equal, not faster. Limiter: 252 VGPR (2 workgroups per WGP; 240
  and less would be 3). It also reads lse and dl per accumulator row (64 more global loads per tile).
- F2 (QK-norm + rope fusion): not started.
- STEADY without the profiler, J per update, corewait, heaptide: not measured.
- `bench/preflight.sh`, `run-tests.sh`: not run. flash-gate and grad-gate not rerun: the parameters are byte-equal to
  the binary that passed them.

## K2: Metis decode kernel in spark. Baseline and design done, kernel written, NOT built, NOT run

- Baseline (receipt `.work/spark-m400/gate.out`, 2026-11-20, `bench/dense-run.sh`, launch path, q8 pack, real engine):
  20-prompt median 1,518 tok/s_gen (min 1,078, max 1,995), forced agreement vs llama.cpp min 96.2%, mean 99.7%. The
  reference arm from the brief: llama.cpp GPU 1,330 (F32) / 1,403 (Q8_0), CPU 8t Q8_0 1,909. Each run is 64 steps
  (42 ms). This is yesterday's receipt, not rerun today.
- Cache: the q8 pack is 110.7 MB, of which the f32 embedding table is 33.5 MB (one row read per token). A token reads
  about 77 MB of q8 weights and scales: under the 96 MB Infinity Cache. Our arm and llama.cpp's Q8_0 arm (74 MB) are
  both IC-resident; llama.cpp F32 (277 MB) is not.
- Launches per token on the launch path, counted from `serve/spark.mojo`: 1 embed + 5 x 12 (rms, qkv, 2 head norms,
  rope + KV, attention, o, rms, gate, up, down) + rms + head + 2 argmax, about 64. At 659 us per token that is about
  10 us per launch. Not yet counted with rocprofv3.
- Design (`kernels/spark_mega.mojo`, uncommitted in the worktree): one persistent kernel, 96 blocks x 256 threads,
  the bounded grid barrier with a fail word (`mega.grid_barrier`), the token loop on the device (`ntok` tokens per
  launch, forced ids from a device buffer). Each phase calls the launch kernels' own bodies: `gemv_q8_row` and
  `head_rms_row` (split out of `amar_gemv_q8` and `pf_head_rms`, same code), `rope_plain_body`, `rope_kv_body`,
  `attn_head_span`, `amar_rmsnorm_cast`, `amar_argmax_part` / `amar_argmax_final`. 50 grid barriers per token in this
  first form.
- Open: build, ISA receipt, residency check, the host wiring in `serve/spark.mojo`, the byte test (logits and KV state
  against the launch path), the BARO_FORCE gate, `bench/ww.sh`. Split attention (T >= 128) and serve mode are not in
  the first form: the launch path stays for them.

## Window floor

Not exercised: no spark run was made in part 2. The existing Metis profile was generated with `--tmax 16384`, so
`bench/min16k.sh` passes; Metis ctx is 4096.

## Gates and cost

- `flash8-ab.sh`: `p2-ab5-summary.txt` (b0, y7, y15 == q2048r; mutant differs), `p2-ab6-summary.txt` (z15, z11 == b0;
  mutant differs), real trainer binaries, 400M corpus, 6 updates, 290,529,280 bytes. Default builds:
  `p2-identity-default-s2048-s4096.txt`.
- GPU: about 17 minutes (estimate: 2 gate jobs, 3 identity smokes, 8 captures). Code: `lops.mojo` +290 lines (three
  kernels and helpers; the old kernels stay as the A/B base and the RDNA4 path), `flash8-ab.sh` 1 line.
- Skills loaded before the first write: mojo-baro, latent-hub, gpu-kernels (+ references inference, persistent,
  isa-rdna3, parity, rules), wavewait, mojo-dev, mojo-baro-operate, memory-optimization, bench-gates (+ gate-authoring,
  gpu-budget), training (+ protocol README, rules), lanes, ops (+ gpu-jobs), article-craft (for this report). Not
  opened: `~/Brain/LocalTraining/README.md` body, bench-gates benchmark-method.
- Mistakes (in `docs/rules.md`): the LDS count taken from source in part 1; an arm read for spills but not against the
  register steps; the gate's summary did not know the new kernel names.

## What would overturn the landed change

A run where `LAT_FY=11` and `LAT_FY=0` differ in `params.f32`, or a quiet-card series where `flash_fwd8t_k` and
`flash_dq8t_k` are not faster than `flash_fwd8_k` and `flash_dq8_k`:
`miniagi/latent/flash8-ab.sh OUT CORPUS VOCAB BASE ARM -- MUTANT` (arms from `.work/mk/build2.sh NAME FX FY`).
