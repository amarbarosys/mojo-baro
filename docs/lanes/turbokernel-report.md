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
