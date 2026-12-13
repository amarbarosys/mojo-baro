# Qwen-in-mojo-baro strategy (Mojo-first)

Default: **Mojo**. Python only as oracle/reference, never the primary loop.

## Canonical path
1. **Resolve settings (required):** `mojo build bench/qwen-harness-loop/qwen_settings.mojo -o .work/qwen-settings && .work/qwen-settings --prompt-file PROMPT --format json|env` (auto mode from prompt).
2. **Inject context (required):** `mojo build bench/qwen-harness-loop/qwen_context.mojo -o .work/qwen-context && .work/qwen-context --prompt-file PROMPT --format json|text` (auto-injects skills + iTools/MCP + rules).
3. **Serve (required):** `QWEN_MODE=auto QWEN_PROMPT_FILE=... bench/qwen-harness-loop/serve_champion.sh` (uses resolver + context when present).
3. **Work/plan loop:** `mojo run -I . tools/qwen_plan_loop.mojo --prompt-file ... --out-dir ... --passes N` (or build to `.work/`).
4. **MCP/tool loop:** `mojo run -I . tools/q4x_mcp_loop.mojo ...`
5. **Consolidation sleep (on mistake):** `mojo run -I . tools/q4x_sleep.mojo --self-test` / prune+snapshot flow; lesson -> neuron/SINDEX; retry until right.
6. **Data prep:** `mojo run -I . bench/qwen-harness-loop/prepare_loop_native.mojo ...`
7. **KV prefix reuse & chunk autotune:** `.work/kv-prefix-reuse --self-test` (stable system prefix for KV cache hits / `state_save`/`state_load`) and `.work/chunk-autotune --self-test` (A/B `Q4X_CHUNK` 4096/8192/16384).
8. **Verify:** real `mojo build`/test/gate command; 256/256 parity before perf claims.

## Rules
- No new Python loop/tool in this area; port existing Python to Mojo when touched.
- Python files kept only as reference until Mojo replacement passes verify.
- One GPU engine at a time; `gpu-wait` for GPU jobs; no `Q4X_NOSYNC=1` for quality; no `Q4X_PREFILL=1` with `Q4X_SPEC>0`.
- Settings preflight required (health idle, tmax 16384, champion pack).
- Required settings (enforced, verbatim from `qwen4_champion.env` profile `serve-shortctx`): `Q4X_TMAX=16384 Q4X_PREFILL=0 Q4X_CHUNK=0 Q4X_SPEC=2 Q4X_SPEC_P=0.7 Q4X_NOSYNC=0 Q4X_WARM=/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm Q4X_WARM_PCT=95 Q4X_DEVARG=1 Q4X_PLE_PREFETCH=1 Q4X_MEGA=1 Q4X_KV_QUANT=f32 Q4X_LOOP_DIR=/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter Q4X_LOOP_MIX=1 Q4X_LOOP_DEPTH=1`.
- Quality honesty: raw `/v1/completions` results are **INVALID for quality**; lm-eval/GSM8K full runs are **BLOCKED greedy-only** (`serve/q4x.mojo` sampling rejection: "q4x serves greedy tokens only"); chat completions with `enable_thinking=false` is the only quality path. No cross-path comparisons.
- `Q4X_KV_QUANT=bf16` is **parity-fail** (diverges at idx5 vs `f32`; keep `f32` default gated). `q8_0` KV is **not implemented** (`serve/q4x.mojo` raises) — there is no quantized-KV path; longctx (262144, f32 only) is UNVERIFIED on 24GB, do not claim 256k until a >16k-token completion receipt exists (2026-12-13).
- Duplicate loops (inventory 2026-12-13): runner/sleep_loop/qlora/MCP each exist as Python + Mojo. Delete the Python side only after its Mojo twin passes the same gate; until then Python is frozen reference, do not extend it.
- Every mistake -> lesson + SINDEX + skill/rule update same turn.

## Status (2026-12-09)
- `serve_champion.sh` + `qwen_context.mojo` + `qwen_settings.mojo` are canonical (mode-split `longctx/shortctx`).
- `q4x_mcp_loop.mojo` allowlisted (no shell passthrough).
- `__mem__` 16k prefix reuse verified: `61.625s -> 1.402s -> 0.971s` and p3mem4 `41.172s -> 0.408s` (reuse 16006/16019, metadata-only).
- `Q4X_KV_QUANT=bf16` parity-fail at idx5 vs f32 (k/v-only 16tok match) => gated off, f32 default.
- 128k chunk A/B 4096 vs 8192 ~same (`1473.252s` vs `1473.023s`); 256k SSE completion proof pending.

## Migration status
- Mojo-native: `tools/q4x_sleep.mojo`, `tools/qwen_plan_loop.mojo`, `tools/q4x_mcp_loop.mojo`, `prepare_loop_native.mojo`, `prepare_starc_sft.mojo`, `train_qlora.mojo`, `merge_peft_adapter.mojo`, `qwen_settings.mojo`, `qwen_context.mojo`, `kv_prefix_reuse.mojo`, `chunk_autotune.mojo`, `kv_quant_check.mojo`.
- Python reference (port/replace): `sleep_loop.py`, `runner.py`, `eval_mined.py`, `mine_transcripts.py`, `build_loop_dataset.py`, `train_loop_spsa.py`, `inspect_*.py`, `tools/qwen-ask.py`, `rewrite_to_mojo.py`.
