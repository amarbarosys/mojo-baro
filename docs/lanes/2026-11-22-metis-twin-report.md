# Lane metis-twin (2026-11-22): two Metis models in one spark process, KV handoff

Base: Metis x4096-p1-a8 (params c4f37558), bake `.work/twin/metis-73m-p1a8.baro.gguf` at 65d5cc1, pack sha c492ed9e.

## S0 single engine (main build)
- dense-run vs llama.cpp: forced agreement min 98.4% mean 99.7% over 18 prompts (bar 90%), p05 and p09 not exercised (ref < 16).
- `tools/baro verify` exit 0. Spark toolgate (ENGINE=baro, port 8871): TOTAL used 55/56 (brain 19/20, js 30/30, web 6/6; max 1 call per message). llama-server A8 seeds read 54-56: spark is inside that spread.

## S1 twins (2ed5ac4)
`bench/metis-twin-gate.sh` (inside gpu-wait, shared, 3 GB): twin0 20/20 twin1 20/20 hand 20/20 rev-differs 20/20; PASS.
Negative control (pre-twin binary as TWIN_ENGINE): `FAIL twins: ready line does not say twins:2`, exit 1.
