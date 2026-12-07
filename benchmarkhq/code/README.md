# Code

## Benchmarks
- HumanEval / HumanEval+ (pass@1)
- MBPP

## Run
```bash
source benchmarkhq/_shared/env.sh
# HumanEval via evalplus (OpenAI-compatible)
evalplus.evaluate --model baro --dataset humaneval --base-url $BARO_BASE_URL --api-key $BARO_API_KEY
# MBPP
evalplus.evaluate --model baro --dataset mbpp --base-url $BARO_BASE_URL --api-key $BARO_API_KEY
```

## Metric
- pass@1 (base and + tests).
