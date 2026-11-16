# Report: nerkyor Qwen3.8-27B vs Forge-gemma4 E2B (lane nerkyor-vs-forge, 2026-11-16)

Brief: `docs/lanes/2026-11-16-nerkyor-vs-forge-brief.md`. Receipts: `exchange/receipts/nerkyor-vs-forge/`.
Skills loaded: qwen38-nerkyor-coder, model-bringup, bench-gates, gpu-lane-budget, mojo-baro, gguf-forensics.

## S1 (in progress): model A cannot run with MTP on today's engine

File A has no Q4_0 tensor, so the q4 pack refuses it, and the kq pack that takes it refuses MTP. A plain decode can run;
the two "A MTP" arms of S3 cannot, unless the engine guard is lifted.

File: `Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP.gguf`, 866 tensors, arch qwen35, 65 blocks (blk.64 = MTP layer),
sha256 `5e2a1784...f57eb`. The card hash in the skill belongs to the `-MTP.gguf` sibling, not this file, so the card check is not done.
Tensor-type table: `exchange/receipts/nerkyor-vs-forge/s1-type-table.txt` (gguf-sweep: 0 NaN, 0 Inf, verdict clean).

| finding | evidence |
|---|---|
| "Q4LynnStyle" is a mixed K-quant layout: Q4_K / Q5_K / Q6_K / Q8_0 body, Q6_K `output.weight`, Q4_K `token_embd`, BF16 `ssm_alpha/beta`. No Q4_0. | s1-type-table.txt |
| Layers 0 to 3 are Q8_0 throughout, middle layers Q4_K / Q5_K, `ffn_down` mostly Q6_K. | same |
| MTP layer blk.64: every 2D tensor is Q8_0, `nextn.eh_proj` included. | same |
| The q4 pack (`--q4`) needs every 2D weight Q4_0 and cannot take A. Not hand-patched, per the brief. | BASELINE "Q4_0 bakes serve a q4 pack" |
| `--kq` keeps raw Q4_K / Q6_K bytes. Q5_K and Q8_0 tensors are rounded to q8 (`kq_mixed` pack, megakernel forced off). | `tools/engine-pack.mojo:8,434`, `serve/engine.mojo:1755` |
| The engine refuses MTP on every kq pack: `kq pack: the MTP draft reads q4/q8 only; set BARO_SPEC=0`. | `serve/engine.mojo:1764-1766` |

Same gap hit TurboFCFusion Q4_K_M on 2026-11-02 (kq 34.4 tok/s, spec VOID).

Boss decision: plain first, then make `--q4` take A (option c). Option a (lift the kq MTP guard) is sized, not built.

### The kq pack of A does not fit, so the q4 pack is the only way to run A at 16k

| pack | bytes | pack-fit at TMAX 16384, 1.2 GB desktop |
|---|---|---|
| kq (`--kq`, Q5_K and Q8_0 rounded to q8) | 23,544,193,024 | NO, needs 25.22 GB in a 24.55 GB pool, over by 0.66 GB |
| q4 (`--q4`, everything requantised to q4_0) | 17,204,711,424 | FITS, headroom 5.68 GB |

Receipt `s1-pack-fit.txt`. The kq plain arm and the kq agreement arm are void. Option c needed no engine change: `tools/engine-pack.mojo` already
dequantises Q4_K / Q5_K / Q6_K / Q8_0 and requantises to q4_0 under `--q4`; only `tools/baro`'s auto-pick (all Q4_0) kept A out. The prereg carries
Amendment 1 for this, committed before any run (36c65a3).

### Option a, size only: MTP on a kq pack

`gemm_kq` (`serve/window.mojo:443`) issues one m=1 GEMV per row of A, so an m = 3 window reads every weight three times and speculation cannot pay.
`kernels/gemv_kq.mojo` has a multi-row kernel (`amar_gemv_kq_rows`, test `kernels/test_gemv_kq_rows.mojo`) that `gemm_kq` does not call. Lifting the
guard means: call it from `gemm_kq` for m <= 4 with a byte-exact test against the per-row path, give the draft head a kq-pack branch (`draft_q4`
is false there), then remove `serve/engine.mojo:1764-1766` and gate with teacher-forced agreement. Estimate L (about 150 to 400 lines, one kernel
integration and one gate round), unmeasured. For A it would also need a smaller kq pack: the 23.5 GB one does not fit, so it only helps models whose
body is Q4_K / Q6_K.

## S2: the q4 pack of A against llama.cpp (teacher-forced, bar frozen first)

Prereg `docs/lanes/2026-11-16-nerkyor-vs-forge-prereg.md` (9c068cc, Amendment 1 36c65a3). Reference: llama.cpp 956591f, CPU, greedy, 64 ids per
prompt (`s2-llama-cpu-ref.tsv`; p17 ended at 37 ids). Engine `501fff57...` built from tree 0046a27, q4 pack, `BARO_SPEC=0`, `BARO_TMAX=16384`,
one resident process, forced per request. Receipts `s2-agree-q4/`, `s2-agree-q4-control/`, `s2-agree-q4-falsifier/`.

Verdict: the q4 pack is a usable copy of A. Median 0.9375 (bar 0.90 passes). The raw minimum is 0.7812 on p09 against a 0.80 bar: it misses, and the
frozen near-tie rule decides it. The control (same binary, second process) moved p09 from 50/64 to 51/64 and p06 from 60/64 to 61/64, so both are near-tie
prompts and leave the minimum; the minimum over the other 18 is 0.8438 (p08, 54/64 both runs), which passes.

| prompt | agree | prompt | agree | prompt | agree | prompt | agree |
|---|---|---|---|---|---|---|---|
| p01 | 61/64 | p06 | 60/64 (control 61) | p11 | 60/64 | p16 | 60/64 |
| p02 | 63/64 | p07 | 62/64 | p12 | 61/64 | p17 | 32/37 |
| p03 | 57/64 (control 57) | p08 | 54/64 (control 54) | p13 | 58/64 | p18 | 64/64 |
| p04 | 63/64 | p09 | 50/64 (control 51) | p14 | 58/64 | p19 | 64/64 |
| p05 | 63/64 | p10 | 62/64 | p15 | 60/64 | p20 | 60/64 |

Disclosures: (1) the control ran p03, p06, p08, p09, not p17 (my glob left it out); p17 is 0.8649, above both bars, so no verdict moves. (2) The K arm and its
bars are void (kq pack does not fit). (3) The Q-versus-llama.cpp loss is the cost of requantising the Q8_0 layers 0 to 3 and every Q6_K tensor to q4_0; it is
not split by tensor type here.
