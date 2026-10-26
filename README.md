# wavegroup

An ML compiler in Mojo for AMD GPUs: a small op graph, a scheduler and a gfx1100 backend that talks to KFD directly.

CLI name: `wg`.

- `kernels/gemm/` the Mojo WMMA GEMM (from our tinygrad work: 1.07x eager, 9.4x under TinyJit vs tinygrad's own GEMM on a 7900 XTX).
- `ref/tinygrad-hang/` hang A/B and window tools from the tinygrad fork, kept as reference; they drive tinygrad.
- `docs/` current truth. History lives in `~/Brain/wavegroup/`.
