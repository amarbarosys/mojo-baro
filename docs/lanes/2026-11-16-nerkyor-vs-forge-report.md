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

Decision for the boss: lift the guard for a kq_mixed pack (the draft would read the q8 MTP layer that A carries), or report A plain only.
Until answered, the lane continues with the plain arm: engine build, kq pack, greedy sanity.
