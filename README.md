# wavegroup

Llama inference in Mojo on the 7900 XTX (gfx1100) that matches llama.cpp token for token and decodes 1.33x faster.
Mojo is the compiler; wavegroup is the model wiring, one planned memory arena and the launch order, on top of our own
kernels and mojo-baro's (imported by include path, never copied). CLI name: `wg`.

## Llama 3.2 1B Instruct Q4_K_M, measured 2026-10-26

| | wavegroup | llama.cpp ca3d5a3e1 (ROCm) | tinygrad (same GGUF) |
|---|---|---|---|
| greedy tokens, `tests/ref_story.txt` | 64/64 equal | reference | 64/64 equal |
| decode | 586 tok/s (400 tokens) | 441 tok/s (tg64) | 45.5 default, 133.6 JITBEAM=2 |
| prefill, 511 tokens | 23.4 ms warm | 27.0 ms (pp512) | not measured |
| weights in VRAM | 800 MB, as stored in the GGUF | | fp16 dequantised at load |

The llama.cpp numbers come from llama-bench, ours from `decode` wall time: same model and GPU, not the same harness.
A same-stint comparison (mojo-baro `bench/llama-stint.sh` method) is still to do.

## Run

```
tools/setup.sh                                              # .venv: Mojo 1.3.0 + MAX 26.8.0, nightly 2026102505
tools/mojo.sh -D WMMA_TB=1 -D WMMA_C_F16=0 -o .work/decode kernels/llama/decode.mojo
gpu-wait run --timeout 300 -- .work/decode MODEL.gguf "$(sed -n 1p tests/ref_story.txt)" 64 [noprefill][mega]
```

Input and output are token ids (no tokenizer yet); greedy only; context up to 512 tokens.

## Layout

- `kernels/llama/`: `weights` (GGUF mmap, one upload), `plan` (arena by liveness from a step list), `llama` (forward
  over T rows: GEMVs at decode, dequant + WMMA GEMM at prefill), `rope` (rope + KV append), `attn_split` (split decode
  attention at head size 64), `decode` (cache, loop, device argmax), `mega` (persistent kernel, opt-in, ~7% slower).
- `kernels/gemm/`: WMMA GEMM and its runner; `kernels/gemv/`: split-K multi-segment GEMV and its bandwidth bench.
- `tools/`: setup, build wrapper, sweeps, `ref_tokens.sh` (llama.cpp reference ids), `tinygrad_decode.py` (baseline),
  `kernel_table.py` (per-kernel time from rocprofv3).
- `docs/`: milestones (`m1`..`m4`), plans and measured levers. History: `~/Brain/wavegroup/`.
