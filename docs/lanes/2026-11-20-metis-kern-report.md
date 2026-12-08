# Metis kernels: report, part 1 of the brief (lane-metis-kern, 2026-11-20)

**Result.** One of three targets was worked, and its speed goal was not met. The trainer's flash attention kernels were
traced, three levers were built, one landed: a wave now skips a key tile that is masked for all its rows.
`flash_fwd8_k` is 4 to 8% faster per launch, the parameters are byte-identical to main's trainer after 6 updates, and the
step time does not move by an amount this box can resolve (noise 3%). The plan's goal for flash (30 to about 18 ms per
update) stands open, with a measured reason. Decode kernels and phone kernels were not started.

## Target 1: training kernels (7900 XTX, S2048, 16,384 ids per update, LACT Training-Metis, never changed)

### Where the flash kernels spend their cycles (wavewait, warm dispatch 22, CU 3, mism 0, quiet card)

| kernel | ms per update (5 launches) | LDS issue | LDS wait (lgkmcnt) | VALU incl. WMMA | barrier | VGPR | LDS bytes |
|---|---|---|---|---|---|---|---|
| flash_fwd8_k | 8.2 | 34.4% | 34.1% | 19.9% | 4.6% | 202 | 36,864 |
| flash_dq8_k | 8.4 | 29.5% | 26.2% | 22.7% | 10.9% | 213 | 33,792 |
| flash_dkv8_k | 13.6 | 28.6% | 25.8% | 19.9% | 12.9% | 229 | 49,152 |

Times: rocprofv3 `--kernel-trace --stats`, main's receipt `.work/metis-opt/pw` (120 updates). Shares:
`docs/lanes/metis-kern-receipts/ww-after-*.txt`. The math is one fifth of a wave's cycles. More than half is
LDS: two 16-byte loads per WMMA operand, one 2-byte store per probability, 16 to 32 2-byte stores per thread and tile
for the transposed copies. A traced `flash_fwd8_k` wave issues about 3,200 LDS instructions; by count of the source that is about 122 per key tile
for 32 WMMAs. That ratio, not memory, is what separates flash (51 TFLOPS as executed, computed from the launch times)
from the GEMMs (82).

A second cost is by design: the scores S = Q K^T are computed three times per layer (forward, dq, dkv) and dP = dO V^T
twice. Executed attention work is 309 GFLOP per layer against 206 useful.

### Levers (frozen arms: `LAT_FX`, `LAT_FQR` build switches; gate `miniagi/latent/flash8-ab.sh`)

| lever | identity vs main `q2048r` | per-launch time vs the base arm, same job, interleaved | verdict |
|---|---|---|---|
| a wave skips a tile masked for all its rows | byte-equal, 290,529,280 bytes, 6 updates | fwd8 -7.7% (2 rounds), -6.2% (4), -4.3% (3); dq8 -0.7 / +4.6 / -3.3%; dkv8 inside the same-code spread | **landed**, default `LAT_FX=1` |
| lse / dl rows loaded before the barrier (dkv8) | byte-equal | dkv8 +16.9% (with the skip, 2 rounds) | falsified, removed |
| 16 waves per tile block (`LAT_FQR=256`) | byte-equal | fwd8 -4.2%, dq8 +4.0%, dkv8 +1.7% | no gain, removed |

- Same code, two binaries (the lane's base arm and main's `q2048r`) differ by 1.7 to 6% per kernel in these jobs. Only
  the forward skip is outside that spread, three runs in a row. The dq8 and dkv8 effects of the skip are not.
- Expected size of the skip: a wave computes about 1 masked tile of 17.5; that is 5.7%, the middle of what was measured.
  It is worth about 0.4 to 0.7 ms of a 146 ms update. STEADY under the profiler: 174.8 (skip) / 173.7 (base) / 169.5
  (main), 3 starts each: no step-level claim.
- The mutant (`LAT_FX=5`, skips the last tile a wave needs) changes the bytes: the identity check sees flash output.
- ISA receipt after: 202 / 213 / 229 VGPR (base 200 / 207 / 227), same allocation granules, no spills, LDS unchanged.
- 16-wave blocks halve tile traffic per FLOP. The likely reason they gain nothing is occupancy: by the register and
  LDS arithmetic (200 to 229 VGPRs, 55 to 61 KB) a WGP holds one 16-wave group where it held three 8-wave groups.
  Not measured directly.

**A wrong turn, stated.** The first captures showed 25.6% memory wait in dkv8 and 20% in dq8. The hoist lever was built
on that. Captures on a quiet card read 3.1% and 1.2%: wavewait's capture job declares 2 GB and ran beside another
lane's job. The interleaved per-kernel table falsified the lever before the trace was understood. Both capture sets are
in the receipts (`ww-before-*`, `ww-after-*`).

### F3, a second stream: measured, not built

The six small kernels (qkn, qknb, rope16, cast16, rms_fwdh, rms_dxg) all have `mem` as top cause in the trace. From
bytes moved and kernel time they already run at 730 to 880 GB/s (qkn 134 MB in 180 us, cast16 100 MB in 114 us,
rope16 100 MB in 138 us), the cache-level ceiling of this card. A second stream cannot add bandwidth, and the GEMMs
fill every CU. What overlap could recover is the launch-boundary drain (about 262 x 18 us = 4.7 ms per update). Not
attempted.

### What the numbers say to do next (not done)

1. **F1, the real lever: LDS instructions per WMMA.** Candidates, none built: P rows written as one 16-byte store per
   wave half instead of 16 2-byte stores (the probabilities sit in 8 accumulator registers; a DPP or permlane transpose
   in registers replaces the store-load round trip); V^T, K^T, Q^T, dO^T written once per layer by the kernel that
   already produces the bf16 q/k/v, so the 16 to 32 scalar stores per thread and tile become vector stores.
2. **One backward kernel.** S and dP once instead of twice: 69 GFLOP per layer, 22% of the executed attention work.
   Needs an accumulation scheme for the side that crosses blocks.
3. **F2, fusion.** The small kernels are bandwidth-bound, so every fused pass is saved bytes. qkn + rope16 for q and k:
   234 MB down to 167 MB per tensor, about 0.9 ms per update by bytes. Not built.

Not measured: J per update (no arm changed the step by a resolvable amount), corewait, heaptide.

## Target 2: decode kernels in spark. Not started

spark serves qwen3 since 8cec749 (brief). No decode megakernel was written and no BARO_FORCE gate was run in this lane.

## Target 3: phones. Not started

`adb devices -l`: Xiaomi 25128PNA1C (6d344501) attached, OnePlus HD1913 absent. No adb call beyond that; the Xiaomi
was assigned to this lane and is free again. The Android pane (w0M:p1) was not live; w01:p1 answered
(`.work/briefs/metis-kern-answer-1.md`). Read from the baro repo, no edit: `mojo-engine/serve_app.mojo` has no qwen3
path (no QK-norm, ChatML prompt only). Interface and model facts are in `~/Projects/mojo/baro/docs/inbox/2026-11-20-metis-kern-note.md`.

## Gates and cost

- `flash8-ab.sh` final run on the cleaned source (`metis-kern-receipts/ab4-summary.txt`): `PASS identity a0 == q2048r`,
  `PASS identity f == q2048r`, `PASS mutant differs from the base`, `PASS flash8-ab identity`. Real trainer binaries,
  the 400M corpus, no stub. flash-gate and grad-gate were not rerun: the parameters are byte-equal to the binary that
  passed them. `bench/preflight.sh` and `run-tests.sh` not run; the merge needs preflight.
- GPU: about 10 minutes (estimate): 4 A/B jobs, 7 capture jobs. Code: `lops.mojo` +11 lines, `flash8-ab.sh` 46 lines.
- Mistakes (in `docs/rules.md`): a lever built on one disturbed capture; arms queued without the ISA receipt; a mutant
  that hit the NaN guard and cost one job.

## What would overturn the landed change

A run where `LAT_FX=1` and `LAT_FX=0` differ in `params.f32`, or a quiet-card series where `flash_fwd8_k` is not faster.
The first is one command: `miniagi/latent/flash8-ab.sh OUT CORPUS VOCAB BASE ARM -- MUTANT`.
