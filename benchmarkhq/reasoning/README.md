# Reasoning

## Benchmarks
- BBH (big-bench hard)
- ARC-Challenge
- GPQA (optional, harder)

## Run
```bash
source benchmarkhq/_shared/env.sh
lm_eval --model local-chat-completions \
  --model_args "model=baro,base_url=${BARO_BASE_URL}/chat/completions,api_key=${BARO_API_KEY},num_concurrent=1" \
  --tasks bbh_cot_fewshot --limit 100 \
  --output_path benchmarkhq/reasoning/results/
```

## Metric
- exact_match / acc_norm per task.
