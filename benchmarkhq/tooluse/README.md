# Tool Use

## Benchmarks
- Local JSON tool_call eval (mojo-baro format)
- BFCL-style (Berkeley Function Calling Leaderboard) when harness available

## Local eval
```bash
source benchmarkhq/_shared/env.sh
python3 benchmarkhq/tooluse/run_local_eval.py --base-url $BARO_BASE_URL
```

## Metric
- valid JSON tool_call rate
- correct tool name
- correct required args present
