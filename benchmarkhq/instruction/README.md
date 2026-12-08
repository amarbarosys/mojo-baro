# Instruction Following

## Benchmarks
- IFEval - verifiable instruction constraints

## Run
```bash
source benchmarkhq/_shared/env.sh
lm_eval --model local-chat-completions \
  --model_args "model=baro,base_url=${BARO_BASE_URL}/chat/completions,api_key=${BARO_API_KEY},num_concurrent=1" \
  --tasks ifeval --limit 100 \
  --output_path benchmarkhq/instruction/results/
```

## Metric
- prompt_level_strict_acc / inst_level_strict_acc.
