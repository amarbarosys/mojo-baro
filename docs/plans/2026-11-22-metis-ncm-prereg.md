# Metis block-NCM, F-series prereg (2026-11-22, each F frozen before its run)

Part of docs/plans/2026-11-22-metis-overnight.md. Clean-room: NCM paper idea only, no NCM code.

## F1: multiscale residual VQ autoencoder exactness (prototype = PyTorch oracle `.work/ncm-f1/f1_vq.py`)
- Data: x4096 ids, 64-id blocks; train p1.u16 (minus last 2M ids) 7/8 + tools.u16 (first 98%) 1/8 per batch.
- Model: embedding + pos, 9 levels of lengths 1,2,4,8,16,32,64,64,64, EMA codebooks of 8192 x 384, dead-code restart,
  2 bidirectional decoder blocks, tied head. AdamW 1e-3, batch 256, 8 minutes on the XTX (gpu-wait, shared slot).
- Held-out: last 2M ids of p1 (text) and tool blocks from the last 2% of tools.u16 (64-id windows holding a
  `<tool_call>` 8172 and its close 8173).
- **Bars:** tool blocks exact (all 64 ids) >= 99%; text tokens >= 99.9%. A miss => fallback: tool calls stay on the
  AR head, NCM only for thinking blocks; also report how exactness moves with more full-length levels.

## F1 results so far
- r1 (restart every update): text tok 99.98% PASS, tool blocks 54.2% MISS (unstable 100 -> 74 -> 95 -> 54%: codebook churn).
- r2 (restart every 200 updates, none after 2000, lr decay): text tok 99.98% PASS, tool blocks 85.5% MISS.
- r3 (r2 + 3 more full-length levels, 12 total; ran beside P1, 2,389 updates): text tok 99.995% PASS, tool blocks 2048/2048 = 100% PASS. **F1 PASS**; seed 2 (4,081 updates, GPU alone): text tok 99.997%, tool blocks 2048/2048 = 100%. **Confirmed on 2 seeds.**

## F0: warm vs cold generator (prototype `.work/ncm-f1/f0_gen.py`, frozen before the run)
- Generator = Metis qwen3 shape (5 x d1024, QK-norm, NEOX rope); warm = x4096 GGUF weights (torch copy checked:
  3.436 nats at T=2048 on the x4096 test tail, trending to the trainer's figure with context), cold = same init code
  without the copy. 64 prefix ids (causal) + one slot per code of every level (level-causal mask), slot input =
  proj(coarser reconstruction) + level embedding; per-level heads to 8192 codes; frozen VQ = F1 r2.
- AdamW 3e-4, batch 32, 8 minutes each, same seed and data order.
- **Bar:** warm test code-CE < cold test code-CE at the end, and warm finest-level accuracy >= cold.
- **F0 amendment (before any F0 number):** frozen VQ = F1 r3 (the passing 12-level VQ, 447 slots), batch 16 under bf16 autocast (OOM at 32 in fp32 beside P1); bar unchanged.
- **F0 result (one seed, 8 min, 2,800 updates):** warm test code-CE 2.286 vs cold 2.205, finest-level acc 0.506 vs 0.508 -> **MISS**. Coarse levels 0-5 near chance in both arms.
- **F0b (frozen before run):** same as F0 with split lr: backbone 5e-5, new parts (proj, level emb, heads) 1e-3, both arms. Bar unchanged (warm CE < cold CE).
- **F0b result:** warm 3.052 vs cold 2.484 (finest acc 0.375 vs 0.462) -> **MISS**. Verdict F0 (2 variants, one seed each): Metis AR weights do not transfer into this block-NCM generator; coarse-level codes near chance in every arm. Decision 2026-11-22 03:5x (overnight, decided alone): F2/F3 Mojo build parked until a cold generator shows usable text; "keep what is good in Metis" goes through distillation (Metis/teacher-written data), not weight transfer. Main line stays AR Metis (P1) + sleep.
