# Chat

## Benchmarks
- MT-Bench (multi-turn, judge model needed)
- Arena-Hard (optional)

## Run
Needs judge model/API (or local judge). Record judge identity.
```bash
source benchmarkhq/_shared/env.sh
# mt-bench style: generate answers then judge
# python -m fastchat.llm_judge.gen_model_answer --model baro --base-url $BARO_BASE_URL ...
# python -m fastchat.llm_judge.gen_judgment --model-list baro ...
```

## Metric
- MT-Bench score (1-10), per category.
