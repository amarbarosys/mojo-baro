# Knowledge

## Benchmarks
- MMLU (5-shot) - broad knowledge
- MMLU-Pro - harder reasoning-heavy MMLU

## Run (lm-eval, OpenAI-compatible)
```bash
source benchmarkhq/_shared/env.sh
# smoke (small subset)
lm_eval --model local-chat-completions \
  --model_args model=baro,base_url=$BARO_BASE_URL/v1/chat/completions,api_key=$BARO_API_KEY,num_concurrent=1 \
  --tasks mmlu_abstract_algebra --num_fewshot 5 --limit 50 \
  --output_path benchmarkhq/knowledge/results/
# full
# --tasks mmlu --num_fewshot 5
```

## Metric
- acc / acc_norm (per task), report macro avg.
