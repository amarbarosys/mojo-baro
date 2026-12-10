# Metis bringup (2026-12-10, worktree proof)

Status: partial proof in `.work/lanes/metis-latent-arch` (`metis-latent-arch`), not merged.

## What passed
- Root cause fixed for 63m/73m serve crash: spark used comptime defaults when GGUF metadata parse failed (`gguf: bad magic` on pack.bin) -> wrong shape/index OOB. Fix: generate profile from GGUF, build engine with profile, repack with matching profile.
- Models (both qwen3, 5 layers, H=1024, FFN=2816, NQH=16, NKVH=16, HD=64, VOCAB=8192, tied):
  - `/home/mario/Models/metis/metis-400m/metis-63m-400m.gguf`
  - `/home/mario/Models/metis/metis-73m-x4096-q4_0-pure.gguf`
- Deterministic smoke PASS (gpu-wait, 16 tokens, identical twice): 63m ids `44 258 336 391 276 258 32 49 57 341 438 272 261 654 3874 265`; 73m ids `41 397 808 301 422 415 397 6332 280 2311 5586 278 1559 3486 280 256`.
- Bench rounds (63m, gpu-wait, 64 tokens): 2035.11 / 2041.34 / 2030.52 tok/s_gen.
- Latent-router proof gate PASS (one OpenAI-ish endpoint, fixed-width latent_ipc-sized msg 320B, difficulty-head heuristic stand-in): untouched latent_bytes=0 and ids match voice-alone; touched latent_bytes=320 and blinded compare recorded. Receipt: `.work/latent-router-gate2/receipt.json`.

## Not done / blocked
- No qwen-level closure (256-contract parity gate, self-describing bake+closure receipt, harness loops/settings convergence).
- No integrated 3-scale server (CPU 1B reflex / 9B megakernel voice / 35B/74GB specialist) with real engine-level miniagi/latent_ipc residual handoff.
- No real idea-4 difficulty head.
- Needs user decision: model role mapping/paths for 1B/9B/35B-74GB and idea-4 difficulty-head spec.
