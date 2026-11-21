# Metis kernels: report, part 2 of the brief (lane-metis-kern, 2026-11-21)

**Result.** K1 landed: the trainer's flash forward and dq kernels are 22 to 24% and 17% faster per launch, with
parameters byte-equal to main's trainer. The plan's goal for flash (30 to about 18 ms per update) is not reached:
flash time under the profiler went from 35.1 to 30.2 ms per update (-14%). K2 landed as an opt-in path: one persistent
kernel decodes Metis on spark at 2,633 tok/s against 1,766 for the launch path, byte-equal, in one-shot runs; serve
mode is not wired.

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

## K2: Metis decode kernel in spark (commit 42aba1d, opt-in `BARO_SP_MEGA=1`)

**Result.** One persistent kernel decodes Metis at 2,633 tok/s_gen (20-prompt median, 2,539 to 2,776) against 1,766
(1,699 to 2,041) for the launch path of the same binary in the same job: 1.49x, per prompt 1.28 to 1.61. Its bytes are
equal to the launch path's. Real engine (sha 831082ac42465ae2; the final-source build 76628803e7c0d112 has the identical
megakernel instruction stream), q8 pack f572b26658f6b41e, 64 tokens per prompt, one timed gpu-wait job, arm order
flipped per prompt, LACT Training-Metis 290 W. Tool for the speed numbers: the engine's own `tok/s_gen` line.

| arm | tok/s_gen | note |
|---|---|---|
| spark megakernel (`BARO_SP_MEGA=1`, 1 launch for 64 tokens) | 2,633 | IC-resident (77 MB of q8 weights per token) |
| spark launch path (about 64 launches per token) | 1,766 | same job; the 2026-11-20 receipt read 1,518 |
| llama.cpp GPU Q8_0 / F32 (brief, llama-bench 2026-11-19, not rerun) | 1,403 / 1,330 | Q8_0 74 MB is IC-resident, F32 277 MB is not |
| llama.cpp CPU 8 threads Q8_0 (brief, not rerun) | 1,909 | |

The reference arm was not rerun in this job, so the ratios to llama.cpp (1.88x GPU Q8_0, 1.38x CPU) compare two days'
receipts; the launch-path ratio is same-job.

**What it is** (`kernels/spark_mega.mojo`, 237 lines): 96 blocks x 256 threads, the bounded grid barrier with a fail
word (`mega.grid_barrier`, reused), the token loop on the device (forced ids from a device buffer, argmax writes the
next id). Each phase calls the launch path's own bodies: `gemv_q8_row` and `head_rms_row` (split out of
`amar_gemv_q8` and `pf_head_rms` in 989058e; those kernels' ISA is instruction-identical before and after),
`rope_plain_body`, `rope_kv_body`, `attn_head_span`, `amar_rmsnorm_cast`, `amar_argmax_part` / `_final`.

**Gate** `bench/spark-mega-gate.sh` (`k2-gate-summary.txt`, `k2-gate-rows.tsv`), bars frozen in 09ce3d2 before the
first run: PASS.
- Bytes: K and V rows of all layers for every position, the last logits row, the last x and the predicted ids are
  byte-equal to the launch path on 20 of 20 prompts (teacher-forced).
- Agreement vs the pinned llama.cpp oracle's tokens: megakernel equal to the launch path on 20 of 20 prompts (min 96.2%,
  mean 99.7%; the launch path is the same-arm control). The reference tokens are the 2026-11-20 gate arm's
  (`.work/spark-m400/arm`, same GGUF, same ids); the oracle did not run again.
- Fail word 0 on every megakernel run; read-back of `BARO_SP_MEGA: 1` and the launch count on every run.
- Mutant (`-D BARO_SM_MUTANT=1`, FFN epilogue operands swapped): differs.
- ISA: 216 VGPR, 8 spills, 2 KB LDS. Residency ceiling 144 blocks (7 waves per SIMD) for a grid of 96.
- wavewait (`bench/ww.sh`, warm dispatch 12, `k2-ww-*.txt`): barrier 69.4% of traced cycles, vmcnt wait 16.7%, valu
  6.2%. One barrier site takes 55% (89.6k cycles per layer). 4 waves were traced: a small sample.

**The first build was wrong on rare tokens, and the byte test caught it.** Tokens and agreement were equal, the bytes
were not. Per-stage checksums put the first difference after an rmsnorm on about 1 token in 5. Cause: my kernel knew N,
eps, the rope base and the attention scale at compile time; the launch kernels get them as arguments. `total / N`
became a multiply by 2^-10 in the megakernel and the hardware division sequence in the launch kernel, and the two
differ by one ulp on rare inputs. Those four values are kernel arguments now; 960 of 960 stage checksums over 64
tokens then matched. A token gate alone would have passed the wrong build.

**Prediction** (09ce3d2): 2,500 to 5,000 tok/s_gen. Measured 2,633, the low end, with the stated reason: 50 grid barriers
per token bind.

**Not done in K2**
- Serve mode. The megakernel runs in one-shot greedy runs only (bench, BARO_FORCE gates). `tools/baro serve` still
  decodes on the launch path: a user of the server does not get this speed yet. UNVERIFIED for serve.
- Context of 128 tokens and more (the launch path switches to split attention there; the megakernel hands back to it),
  sampling, grammar, logprobs, steer, implants: launch path.
- Fewer barriers: rms and the head norms folded into their consumers, attention spread over all 96 blocks (it uses 16).
  The trace says this is the next step; the barrier site was not mapped to its phase.
- Launches per token by rocprofv3 (counted from the source: about 64; the megakernel run prints 1 launch for 64 tokens).
- `bench/preflight.sh`, `run-tests.sh`, Q8_0 vs F32 pack comparison, J per token. `tools/ci-checks.sh` was run: the
  five new settings and the kernel census are documented (KERNELS.md, settings, OPERATE-AUDIT regenerated); 1 check
  still fails, `docs/phone-adreno.md` -> `docs/DEVICES.md` (a wavewait path), unchanged from main.

## Window floor

Runs used the existing Metis profile (`.work/spark-m400/src/profile.mojo`, `TMAX 16384`), so `bench/min16k.sh` was
not hit and no floor was edited. Metis ctx is 4096; prompts were 16 to 37 ids plus 64 generated.

## Gates and cost

- `flash8-ab.sh`: `p2-ab5-summary.txt` (b0, y7, y15 == q2048r; mutant differs), `p2-ab6-summary.txt` (z15, z11 == b0;
  mutant differs), real trainer binaries, 400M corpus, 6 updates, 290,529,280 bytes. Default builds:
  `p2-identity-default-s2048-s4096.txt`.
- `spark-mega-gate.sh`: `k2-gate-summary.txt` (20 prompts, PASS).
- GPU: about 22 minutes (estimate: 3 gate jobs, 3 identity smokes, 9 captures, 6 short K2 debug runs). The K2 debug
  runs ran between another session's training chunks. Code: `lops.mojo` +290 lines (three kernels and helpers; the
  old kernels stay as the A/B base and the RDNA4 path), `spark_mega.mojo` 237, `spark.mojo` +81, gate 71 lines.
- Skills loaded before the first write: mojo-baro, latent-hub, gpu-kernels (+ references inference, persistent,
  isa-rdna3, parity, rules), wavewait, mojo-dev, mojo-baro-operate, memory-optimization, bench-gates (+ gate-authoring,
  gpu-budget), training (+ protocol README, rules), lanes, ops (+ gpu-jobs), article-craft (for this report). Not
  opened: `~/Brain/LocalTraining/README.md` body, bench-gates benchmark-method.
- Mistakes (in `docs/rules.md`): the LDS count taken from source in part 1; an arm read for spills but not against the
  register steps; the gate's summary did not know the new kernel names; a megakernel that folded the launch
  kernels' runtime arguments into constants; two block removals that joined two source lines.

## What would overturn the landed change

A run where `LAT_FY=11` and `LAT_FY=0` differ in `params.f32`, or a quiet-card series where `flash_fwd8t_k` and
`flash_dq8t_k` are not faster than `flash_fwd8_k` and `flash_dq8_k`:
`miniagi/latent/flash8-ab.sh OUT CORPUS VOCAB BASE ARM -- MUTANT` (arms from `.work/mk/build2.sh NAME FX FY`).

For K2: one prompt where `BARO_SP_BYTES` of the two paths differs, a non-zero fail word, or a quiet-card run where the
megakernel is not faster: `bench/spark-mega-gate.sh ENGINE PACKDIR REFDIR OUT MUTANT_ENGINE`.
