# benchmarkhq

Benchmark harness for mojo-baro models (Qwen4-35B q4x first).

## Layout

- `_shared/` common env, server helper, score template
- `knowledge/` MMLU / MMLU-Pro
- `math/` GSM8K / MATH
- `code/` HumanEval / MBPP
- `instruction/` IFEval
- `reasoning/` BBH / ARC / GPQA
- `chat/` MT-Bench style
- `longctx/` RULER / needle (>=16K)
- `tooluse/` tool-call evals (BFCL-style + local)
- `model-card/` amarbaro model card template + facts template

## Rule

- Run benchmarks under `gpu-wait run` when they use GPU.
- Record model, commit, env, prompt template, and score in `results/<date>-<model>.md`.
- Never claim a score without the command and log path.
- Long-context tests use >=16K.

## Quick start

```bash
# 1) start server (keeps model loaded, prefix cache friendly)
cd /home/mario/Projects/mojo/mojo-baro
bash benchmarkhq/_shared/serve.sh

# 2) run one area
bash benchmarkhq/math/run_gsm8k_smoke.sh

# 3) record
cp benchmarkhq/_shared/result-template.md benchmarkhq/math/results/<date>-qwen4-35b-q4x.md
```

## Server contract

Preferred: one persistent BARO_SERVE q4x session (JSON-lines protocol, see `tools/q4x_mcp_loop.mojo`) for KV/prefix reuse.
For lm-eval/evalplus, run an OpenAI-compatible wrapper endpoint and point `BARO_BASE_URL` to it.
Keep one session, stable system prefix, no mid-run model/env switch.
