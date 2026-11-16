# Report: gemma4 decode attention kernel (lane-gemma4-attn, 2026-11-16)

Skills loaded before the first edit: `gpu-kernels`, `mojo-gpu-fundamentals`, `mojo-syntax`, `mojo-lean`,
`mojo-nightly-lane-builder`, `inference-kernels`, `rdna3-isa`, `kernel-parity`, `bench-gates`, `wavewait`,
`memory-optimization`. Also read: `gpu-kernels/rules.md`, `bench-gates/rules.md`, `gpu-lane-budget`,
`llm-benchmark-method`, `reverse-arm-gates`, `determinism-triage`, `persistent-kernel-gfx11`.

## Predictions, frozen before the first timed run (commit of this file)

Instrument: `test_gemma4_attn bench`, microseconds per launch from the host clock, N launches per sync, 11 blocks,
median; cold = KV rotated over 268 MB of disjoint pages (page table + slot), warm-up 0.4 to 1.5 s before each arm.
Reference arm: the existing per-head kernels at the same shape (`amar_attn_decode_swa_gated`, and
`amar_attn_split_part` + `amar_attn_split_merge`). Bytes floor at 700 GB/s: K + V rows read once.

| shape | bytes | floor | new kernel, cold | reference, cold |
|---|---|---|---|---|
| S: HD 256, window 512, T >= 512 | 1.05 MB | 1.5 us | 6 to 12 us, one launch (nsplit 1, 8 blocks) | 10 to 25 us |
| F: HD 512, full, T 512 | 2.1 MB | 3 us | 8 to 16 us | 12 to 30 us |
| F: HD 512, full, T 4096 | 16.8 MB | 24 us | 50 to 100 us at the best nsplit | 150 to 600 us |
| F: HD 512, full, T 16384 | 67 MB | 96 us | 150 to 300 us at the best nsplit | 400 to 1500 us (split), > 3 ms (one launch) |

Split threshold (full attention): nsplit > 1 starts to pay between T 1024 and T 2048.
Falsifier: the new kernel at its best nsplit is slower than the best reference arm on any F row with T >= 4096.
No adoption bar (repo rule 2026-10-09): a miss means find the limiter, not drop.
