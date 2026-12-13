# Qwen4 35B (q4x) resources

Resources used by the q4x engine/agent loop. Paths default to local cache/model layout; override by env.

## Model / pack
- Qwen version (ours): **Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO** (q4x, `qwen4exp` arch).
- GGUF (BARO): `$BARO_PACK` default `/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf`
- Tokenizer: `$TOKENIZER` default `/home/mario/Models/Qwen3.5-35B-A3B-tokenizer/tokenizer.json`
- Warm cache: `$Q4X_WARM` default `/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm` (`Q4X_WARM_PCT=95`)

## Looped transformer (required)
- Loop adapter (runtime): `$Q4X_LOOP_DIR` default `/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter` (`loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json`), `Q4X_LOOP_MIX=1`, `Q4X_LOOP_DEPTH>=1` (enforced by `serve/q4x.mojo` and `bench/qwen-harness-loop/serve_champion.sh`).
- Looped model/training artifacts: `/home/mario/Models/looped-qwen4-35b-a3b/` (checkpoints/data/eval).

## Serve / parity
- Canonical serve: `bench/qwen-harness-loop/serve_champion.sh` (enforces loop adapter, no prefill+spec, no `Q4X_NOSYNC=1` for quality runs).
- Parity gate (256 IDs): `bench/q4x-35b-check.sh OUT ENGINE MODEL WARM [MIN_TOK_S [REFERENCE_IDS]]` (uses `gpu-wait`).
- Long context: `Q4X_TMAX>=16384`, longctx `Q4X_PREFILL=1 Q4X_CHUNK=8192 Q4X_SPEC=0`; no prefill+spec.
- Prefix reuse: `state_save`/`state_load` = `"__mem__"` (needs `Q4X_PREFILL=1`; not with `Q4X_LOOP_PASS_BANKS=1`).
  KV is reused in place; the recurrent state (conv/SSM/PLE history) holds only the latest position, so prefill
  copies it to host RAM at the first and last 5 role-boundary hints and at the prompt end (`MEM_SNAPS` = 7 slots),
  and a later prompt restarts from the longest snapshot inside its common prefix. Over HTTP: chat `"cache_prompt": true`
  (ignored with `checkpoint`/`checkpoint_id`; other engines answer it with their state_save/state_load error).

## Agent harness
- Code-agent loop: `bench/qwen-harness-loop/code_agent_loop.py`
- Runner: `bench/qwen-harness-loop/runner.py`
- False-fix guard: `bench/qwen-harness-loop/false_fix_guard.py`
- Sleep/consolidation: `bench/qwen-harness-loop/sleep_loop.py`, `tools/q4x_sleep.mojo`
- Coding-agent gate: `bench/qwen-harness-loop/coding_agent_gate.py`, `coding_agent_gate.jsonl`
- Workflow: the Qwen code-agent workflow doc and enforcement checklist (harness lane docs, not yet committed to this repo).

## Evidence (local)
- 256/256 parity + 20/20 identity 1:1 mega gate: `~/Brain/mojo/mojo-baro/notes/2026-12-10-q4x-megakernel-v2-standard.md`
- Agent hardening: `~/Brain/mojo/mojo-baro/notes/2026-12-10-qwen-agent-hardening.md`
- Lessons: `~/Brain/SINDEX/mojo-baro.md`

## Import on request
Model/adapter/warm files are large and local. Keep them under `/home/mario/Models/Qwen4-35B-A3B-BARO/` (or set env vars above). Do not copy weights into the repo; use paths/env.
