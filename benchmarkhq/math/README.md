# Math

## Benchmarks
- GSM8K (5-shot) - grade school math
- MATH - harder competition math

## Run
```bash
source benchmarkhq/_shared/env.sh
lm_eval --model local-chat-completions \
  --model_args "model=baro,base_url=${BARO_BASE_URL}/chat/completions,api_key=${BARO_API_KEY},num_concurrent=1" \
  --tasks gsm8k --num_fewshot 5 --limit 100 \
  --output_path benchmarkhq/math/results/
```

## Metric
- exact_match / flexible_extract.
