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
