# Multi-session serve (street-sim AI lab), plan 2026-11-06

N sessions on one Ornith-1.5-9B kq engine need a decode step that reads the weights once for N rows; the
server and the admission wire already exist, the row kernels for distinct requests do not. Brief:
`briefs/2026-11-06-multi-session-serve.md`.

## What exists (read 2026-11-06)

| piece | state |
|---|---|
| `baro-serve` admission | A3(a): N request lines in flight on the wire, ids routed. Engine still serial. |
| per-slot state | A3(b): KV pool and rings sized `SEQ_CAP` slots, page table. |
| one-launch rows over distinct requests | NOT BUILT. `exchange/lane-A3-c-kernel-request.md` (five `RowDesc` kernels) never started. |
| pair engine `BARO_SEQS=2` | MoE megakernel only, R = 2, `KV_SHARE` needs `SEQ_CAP <= 2`. Not the dense kq path. |
| kq decode m = 1 | launch path 98.3 tok/s (Mojo 1.2), megakernel same ids. |
| kq prefill | WMMA GEMM, 0.97x llama.cpp time at 1K. Not bit-exact with replay. |
| prefix reuse | `serve/prefix.mojo` checkpoints (KV + SSM state snapshot), pinned system checkpoint. Serial. |
| tools | `tools` reach the template, `tool_calls` parsed. `tool_choice` not read. |

## Design

```
HTTP x N --> baro-serve (--parallel N, 429 past slots/KV pool) --lines--> engine BARO_SEQS=N
engine loop:  admit -> prefill one request (restore shared prefix: copy SSM state, map prefix KV pages read-only)
              -> one batched decode step over every active slot -> emit tok lines -> free slot on done
```

- Slot = conv ring + SSM state + page list. Prefix pages are refcounted and shared read-only; a session's own
  pages start after the prefix end (the partial tail page is copied, never shared writable).
- Batched step: every GEMM reads the weights once for R rows; each row dots in the m = 1 per-element order
  (`gemv_kq.kq_lane_part`), so a row's ids do not depend on N. Attention, conv, delta, gated-out, rope, norm,
  argmax: per-row descriptor `(pos, page base, state base)`, row = `block_idx.y`, m = 1 arithmetic.
- P6 harness before kernel: first the batched loop with N serial m = 1 launches per step (identity and
  scheduler), then the row kernels one at a time, each with a byte test against m = 1.
- Memory: the pool is sized from `--kv-ceiling-gb` (measured free VRAM); admission refuses with 429 when the
  pages for `prompt + max_tokens` do not fit. Pages are freed at `done`.

## Phases and checks

| # | item | check | LOC |
|---|---|---|---|
| 0 | 20 states `bench/ailab/states/*.json`, load driver, baselines (current serve, llama-server `--parallel N`) | driver runs N = 1, 4, 16, 32 on both | M |
| 1 | `tool_choice` (none / auto / required / named -> grammar), `--parallel`, 429 | cargo test + HTTP | S |
| 2 | engine `BARO_SEQS=N` dense: slots, scheduler, prefix share, serial-row step | N = 16 ids == N = 1 ids, 20/20 | L |
| 3 | row kernels: gemv_kq rows, attn rows, ssm rows, elementwise rows | byte test vs m = 1 per kernel | L-XL |
| 4 | gates: parity, throughput table, 1,000-burst stability | `bench/ailab/*.sh` | M |
