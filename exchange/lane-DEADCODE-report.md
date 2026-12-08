# lane-deadcode report (2026-11-15)

Code-fire leads (rounds 1-2, `docs/lanes/2026-11-15-code-fire-report.md`, `-r2-report.md`) acted on, each checked by grep + graph.

- `50986da` delete dead `embed_sort_k` (miniagi/latent/lops.mojo), `_opt_field` (serve/front/api.mojo): -20 lines (q4k_dot_u reverted, needs a wavewait capture: next kernel lane).
- `753df62` one `greedy_tokenize` in grammar/trie.mojo, four byte-identical copies now import it: -93 lines.
- `fcf0beb` delete dead `Vocab.bytes_of` (grammar/vocab.mojo): -3 lines.
- `4f6739a` register BARO_PG_FROM/TO, regenerate KERNELS.md and OPERATE-AUDIT.md, rule.
- Kept: ternary wrappers gemm_q2b3/tq1/tq2 (only callers keeping matmul_ternary kernels registered), vendored-library leads
  (imkit, uregex, toml, json: public API), view_bf16 (2 x 8 lines across dirs).

Checks: `bench/preflight.sh` PASS 41ddababcf11 (CPU: ci-checks, every test build, all engines, cargo).
`./run-tests.sh` under gpu-wait: FAIL: 0 (none) PASS run-tests: all tests, pack .work/engine-pack-q4 
