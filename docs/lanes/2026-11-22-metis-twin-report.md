# Lane metis-twin (2026-11-22): two Metis models in one spark process, KV handoff

Base: Metis x4096-p1-a8 (params c4f37558), bake `.work/twin/metis-73m-p1a8.baro.gguf` at 65d5cc1, pack sha c492ed9e.

## S0 single engine (main build)
- dense-run vs llama.cpp: forced agreement min 98.4% mean 99.7% over 18 prompts (bar 90%), p05 and p09 not exercised (ref < 16).
- `tools/baro verify` exit 0. Spark toolgate (ENGINE=baro, port 8871): TOTAL used 55/56 (brain 19/20, js 30/30, web 6/6; max 1 call per message). llama-server A8 seeds read 54-56: spark is inside that spread.

## S1 twins (2ed5ac4)
`bench/metis-twin-gate.sh` (inside gpu-wait, shared, 3 GB): twin0 20/20 twin1 20/20 hand 20/20 rev-differs 20/20; PASS.
Negative control (pre-twin binary as TWIN_ENGINE): `FAIL twins: ready line does not say twins:2`, exit 1.

## S2 task 1: planner -> tool caller (56 toolgate rows, one twin process, greedy)
| arm | used/56 | valid |
|---|---|---|
| single (one model, plain turn) | 52 | 56 |
| kv (A plan as KV -> B) | 39 | 40 |
| text (A plan pasted in B's turn) | 35 | 35 |
| empty KV | 38 | 39 |
| shuffled KV (other item's plan) | 42 | 44 |
| corrupted KV (random ids) | 27 | 28 |
Prefill positions per B arm (mean, all tool rounds): kv 195, text 245. No window-full turn. max 1 call per message.

Against the frozen predictions:
- P1 MISS: kv 39 vs text 35, gap 4 > 3.
- P2 MISS: kv prefill 80% of text (bar 25%): B's turn and the tool responses dominate, A's plan is short.
- P3 MISS: kv vs empty +1, vs shuffled -3. The plan A writes carries no signal B uses.
- P4 MISS: kv vs single -13 (predicted -2 to +4). The role split costs: B's turn (forced empty think, then a call) is
  off Metis's training format, and every split arm loses 10-25 rows against one model.
- P5 PASS: corrupted KV is the lowest arm (27).
- Driver check: the single arm here reads 52/56; metis-toolgate on the same model and engine read 55/56. The 3-row gap is
  the hand-rendered chat format (B arms share it, so arm-to-arm comparisons stand; absolute numbers read 3 low).
Reading: at 73M, a planner/caller split through KV does not help tool calling; the content of A's plan is not used
(empty and shuffled match kv). Limiter named: B's turn format, not the KV mechanism (byte-proven in S1).
