# Long Context (>=16K)

## Benchmarks
- RULER (needle, multi-needle, QA at length)
- Simple needle-in-haystack smoke

## Rule
- Minimum context tested: 16384 (project rule).
- Record TMAX, KV mode, and actual prompt tokens.

## Run
```bash
source benchmarkhq/_shared/env.sh
# RULER (requires ruler harness)
# python ruler/run.py --model baro --base_url $BARO_BASE_URL --length 16384 32768
```

## Smoke (local)
```bash
python3 benchmarkhq/longctx/needle_smoke.py --base-url $BARO_BASE_URL --context 16384
```

## Metric
- retrieval accuracy by context length.
