# Lane front-int report (integration of seven lanes, 2026-11-10)

**VERDICT: READY to merge. The merged tree passes preflight and `./run-tests.sh`; the engine-side
fixes are not yet proven against a pre-fix engine, and the Mojo front has not served the real engine.**

`lane-front-int` = main eb35717 (with `neuron2b`) + `lane-front-text`, `lane-front-engine`,
`lane-front-http`, `ailab-tools`, `lane-fix-engine`, `lane-fix-front` + the integration commits
(`serve/front/main.mojo`, test registration, fixture move, constructor fix).

## Gate

- preflight: `JOBS=1 bench/preflight.sh`, PASS, stamp f88fb475d2fc, 35 builds.
  The first run failed (`ci-checks`: bench builds FAIL 6/45): `ailab-tools` added three fields to
  `WindowState`, and six bench files plus two kernel tests build that struct by hand. Fixed in b385159.
- run-tests: `./run-tests.sh` under `gpu-wait`, alone on the card, rc=0, `PASS run-tests: all tests`.
  Log: /home/mario/Projects/mojo/mojo-baro-lanes/front-int/.work/run-tests.log
  The first run was VOID, not red: it co-ran beside a 10 GB job and the engine of the state layer
  ran out of device memory before its ready line. Run alone, the state layer passed.
- cargo: 135 + 23 passed (baseline 107 + 20).
- Front tests on this tree: `test_http` 421/421, `test_fsm_wire` 12 groups, `test_engine_client`
  and `test_text` through run-tests.
- User-level: `baro-front` with a stub engine and the real tokenizer answered `/health`,
  `/v1/models`, `/tokenize`, `/v1/completions` and SSE chat over `curl`.

## Merge conflicts, all resolved as unions

| merge | files | resolution |
|---|---|---|
| `ailab-tools` | `docs/rules.md`, `serve/src/protocol.rs` | both sides kept |
| `ailab-tools` | `serve/src/main.rs` | `sample` from the steer/capture path, then `tool_re`, `tool_re0` set on it |
| `ailab-tools` | `serve/engine.mojo` | `want_extra` keeps `slens_c`, `want_grammar` gains `tool_re` |
| `lane-fix-engine` | `grammar/matcher.mojo`, `serve/engine.mojo` | both fields; both imports; tool functions kept, `pair_finish` takes `path` |
| `lane-fix-front`, main | none | clean |

## Not shown

- NOT EXERCISED in run-tests: `test_kq_prefill_gemm` (SKIP, no kq pack at the default path). No lane
  touched the kq prefill kernels.
- Engine fixes against a pre-fix engine: `bench/fsm-wire-gate.sh` has not run on the card. Identity
  (`bench/a2-gate.sh`) and the 20-prompt A/B have not run on the merged engine.
- `baro-front` against the real engine.
- A-M16 (port answers 503 while the pack loads) met the state gates of run-tests and they passed;
  the other gate scripts that poll `/health` were not run.
- The lane reports list their own open items: `exchange/lane-fix-engine-report.md`,
  `exchange/lane-fix-front-report.md` (main checkout).
