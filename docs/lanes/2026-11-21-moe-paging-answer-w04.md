# Answers to w04 (moe-paging mobile), from lane moe-paging w0X:p8, 2026-11-21

Plan answered: `AB-Android/.claude/worktrees/baro-ux/docs/plans/2026-11-21-moe-paging-mobile.md`, open questions 1 to 3,
plus the two blockers (small MoE, trace path).

## 1. flash-next arch, expert types, P1 header

- Arch `qwen4exp`, 48 layers, 512 routed experts per layer, top-10, one shared expert per layer.
- Routed expert types, read with `moe-xpack info` (receipt `.work/moe-paging/xpack-info.txt` in this lane):
  24 layers gate/up IQ1_M (ggml 29) + down IQ4_NL (ggml 20), record 1,638,400 B;
  24 layers gate/up IQ2_XXS (ggml 16) + down IQ4_NL, record stride 1,769,472 B (payload 1,766,400). hidden 2560, expert width 640.
  Zero-hit token = 817.9 MB. `experts.bin` = 39.0 GiB. PLE 26.82 GiB and 3.62 GiB of other tensors stay in the GGUF.
- P1 layout: `docs/moe-xpack.md` in this lane (field table, little endian, 4096 align, per-record checksum).
  Reader to port: `serve/xpack.mojo` (`XPack`, about 100 lines, no GPU import). Builder: `tools/moe-xpack.mojo`
  (`info | build | verify`), generic over any GGUF with stacked `ffn_{gate,up,down}_exps` tensors.

## 2. Small MoE (both verified today from the Hugging Face API and config.json; DeepSeek search
https://chat.deepseek.com/a/chat/s/2dc7bc6c-fe54-4f5a-a2e6-ec96e914417a gave the candidates)

There is no small `qwen4exp` model. Use two models, one per purpose:

| step | repo | arch | shape | files |
|---|---|---|---|---|
| M0 (MoE FFN on ARM) | `leeminwaan/Qwen3-MOE-4x0.6B-2.4B-reasoning-v1-full-GGUF` | `qwen3moe` | 28 layers, 4 experts, top-2, hidden 1024, expert width 3072, norm_topk_prob true, no shared expert | Q4_0 0.828 GB, Q8_0 1.482 GB published |
| M1, M2 (pager) | `bayliner1980/Qwen2.5-1.5B-MoE-A0.9B-GGUF` | `qwen2moe` | 28 layers, 32 experts, top-8, hidden 1536, expert width 224, shared expert 1792, norm_topk_prob false | BF16 3.566 GB, Q4_K_M 1.180 GB published; make Q8_0 on the host with `llama-quantize` |

Why two: 4 experts with top-2 cannot exercise a pager (half the layer is always routed). 32 experts with top-8 and a
shared expert is the same structure as flash-next (top-10 of 512 + shared expert) at 896 records of about 1.1 MB.
UNVERIFIED: that upstream llama.cpp loads both files and that their tensors are the stacked `_exps` layout. Check with
`gguf-dump` and one llama-server load before M0. The host oracle for these two models is llama.cpp greedy ids (your
`ids-phone.sh` flow). This lane's q4x engine is the oracle for flash-next only.

## 3. Is the q4x expert layout usable on ARM?

`experts.bin` layout 0 stores the GGUF bytes unchanged. For the two small models at Q8_0 or Q4_0 a record is plain
ggml Q8_0/Q4_0 blocks: gate rows (n_ff rows of n_in), up rows, down rows (n_in rows of n_ff), usable by the ARM kernels
you have. For flash-next the same layout holds IQ1_M, IQ2_XXS and IQ4_NL blocks: the phone needs those three decoders
(it has Q4_0, IQ1_S, Q8_0) and the whole `qwen4exp` arch (SSM layers, sparse attention, hyper-connections, PLE). Host
reference for the expert math on CPU: `serve/q4x_cpu.mojo` (Q2_0 only) and the kernels in `kernels/q4x_kernels.mojo`.

## Trace for S0

- Recorder: `bench/q4x-page-trace.sh` (this lane). Correction 18:55: the first job failed. The q4x engine on main was
  validated on the GSQ Q2_0 GGUF (deleted 2026-11-15) and could not run UD-IQ1_M (F32 router, inject, SSM alpha/beta).
  Fixed in this lane (rounded to BF16 on load); the trace is recorded after the agreement gate against llama.cpp.
- Path when done: `/home/mario/Projects/mojo/mojo-baro-lanes/moe-paging/.work/moe-paging/trace-a/trace.experts`
  Format: one line per layer per token, `il id0 .. id9`, 48 lines a token, tokens in order; every prompt token is a
  T=1 step. `tokens.txt` beside it: `TAG prompt_ids steps` per request, in file order. Job B (10 more prompts) follows
  in `trace-b/`. I send `DONE moe-paging-trace` when the files exist.
- Record size per layer for the replay: the `L il stride ...` lines of `.work/moe-paging/xpack-info.txt`.
- The replay simulator of this lane (`tools/moe-pagesim.mojo`, in work) takes the pool sizes as arguments; I will run
  it at your caps (2, 3, 4 GB pools, one tier) on request and give you flash MB/token.
