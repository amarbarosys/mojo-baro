# Qwen Harness Loop (standard, Mojo-first)

Default Mojo. Python files are reference/oracle only; see `STRATEGY.md`.

Standard: **qwen4 does the work under clear instructions**. When wrong, fix is sent instantly and consolidation sleep runs until it gets it right.

## Loop
1. **Work**: qwen gets task + consolidated lessons (sleep memory).
2. **Verify**: deterministic checker (`expect_claim` + required evidence tokens / command result).
3. **Wrong -> instant fix**: failure reason + output becomes a lesson entry.
4. **Consolidation sleep**: lesson appended to `lessons.md`; next round reloads lessons before prompting.
5. **Repeat until right** (or max rounds).

## Run (required champion settings)
```bash
# 1) start server (canonical settings, required)
bench/qwen-harness-loop/serve_champion.sh

# 2) run loop (refuses wrong pack/tmax/health)
QWEN_URL=http://127.0.0.1:8092/v1/chat/completions \
QWEN_HEALTH=http://127.0.0.1:8092/health \
python3 bench/qwen-harness-loop/sleep_loop.py
```

Required settings (enforced): `Q4X_TMAX=16384`, `Q4X_WARM=q4_40_bench.warm`, `Q4X_WARM_PCT=95`, `Q4X_DEVARG=1`, `Q4X_PLE_PREFETCH=1`, no `Q4X_NOSYNC=1`, no `Q4X_PREFILL=1`+`Q4X_SPEC>0`, one gpu-wait engine, pack=`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf`.

## Files
- `cases.jsonl` - eval/work cases (prompt + expected claim/evidence)
- `lessons.md` - consolidated sleep memory (wrong->fix)
- `rounds/*.json` - per-case round receipts
- `rounds/summary.json` - pass/fail summary
- `runner.py` - loop runner

## Evidence (2026-12-08)
- qb-offset: pass rounds=5 (started with 502/degenerate + missing evidence; lessons consolidated; final pass)
- tmax-protocol: pass rounds=2 (wrong claim false -> lesson -> pass)
- nosync-quality: pass rounds=1

## Rules
- Qwen does work; verifier decides.
- No silent wrong answer: every wrong produces a lesson.
- Keep lessons short, concrete, evidence-backed.
- GPU/parity claims still need real gates (`bench/q4x-35b-check.sh` 256/256).
- Every wrong step updates sleep memory + Brain note + SINDEX lesson.
- Base system prompt: `~/Brain/mojo-baro/qwen4-system-prompt.md` (loaded by `runner.py` and `sleep_loop.py`; override with `QWEN_SYSTEM_PROMPT`). Loop-specific format contract is appended by each runner.
- Qwen prompt includes KV/latent awareness via `.work/qwen-context` (`qwen_context.mojo`, required).
- **After every task: update relevant skills** (method + domain skill) with rule/receipt/lesson.

## Status (2026-12-09)
- Continuous mined-holdout sleep loop running via `sleep_loop.py` (4667 holdout, 20579 train mined). Score = `0.3*format + 0.7*recall`.
- Recall-collapse fix: explicit `CHECK token/value (copy into CHECK line)` in prompt + recall-weighted score. Post-fix rounds: `0.675 (r0.75) -> 0.76 (r1.0 best) -> 0.56 (r0.8, 2x502 degenerate)`.
- SPSA loop_adapter_mlx probes (steps 001-009, eps 0.001-0.05, batch 6-24, mix_a/mix_b/norm/all): delta 0.0 on format/recall reward. Needs token-level/logprob reward.
- Stopped on request 2026-12-09; GPU freed. Evidence: `.work/qwen-sleep-loop.log`, `.work/loop-spsa/`.
- **2026-12-09 (`313a501`):** Added `qwen_context.mojo`, mode-split (`longctx`/`shortctx`) in `qwen_settings.mojo` + `serve_champion.sh`, allowlisted MCP dispatch in `tools/q4x_mcp_loop.mojo`, `kv_prefix_reuse.mojo`, `chunk_autotune.mojo`, `qlora_pipeline.sh`. Verified `__mem__` 16k prefix reuse (`61.625s -> 1.402s -> 0.971s`); `Q4X_KV_QUANT=bf16` marked parity-fail (gated off, `f32` default).
- **2026-12-09 (p3mem4 verify):** explicit `__mem__` prefix reuse 16k PASS `41.172s -> 0.408s` (reuse 16006/16019, metadata-only save/restore; buffer-copy snapshot OOMed). f32 256/256 parity PASS (`.work/p3mem4-f32/`, 172.80 tok/s). 128k chunk A/B 4096 vs 8192 ~same (`1473.252s` vs `1473.023s`). 256k SSE proof not run.
- **2026-12-13 known limits:** longctx/256k UNVERIFIED — no quantized KV path (`q8_0` raises not-implemented in `serve/q4x.mojo`, `bf16` parity-fails idx5), f32-only at 262144 unproven on 24GB. Tokenizer sha256 pinned in `qwen4_champion.env` (`Q4X_TOKENIZER_SHA256`), verified by `serve_champion.sh` before launch. Bench tok/s without warm hit/miss lines is not comparable.
