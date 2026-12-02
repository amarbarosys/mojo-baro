# Task server: settings save and supervised restart

Lane `lane-settings`, builder "settings/server". Skills loaded: mojo-baro, dev-practice-hub, bench-gates, ops.
Contract: `docs/design/settings-lane.md` sections 2 (D4, D5), 4, 5, 10. API reference: `docs/settings-api.md`.

## What landed

| commit | content |
|---|---|
| 8874151 | `GET /v1/settings`, `serve/src/settings.rs`, three asset rows, `BARO_WEB_DIR` dev override |
| 3e5b8f3 | `POST /v1/settings`: validation, `FILE.prev` + `FILE`, relaunch by `exec`; 9 unit tests |
| ffe93de | `tools/baro-settings.sh` (serve-supervised, show) and the three `tools/baro` seams (9 added lines) |
| 7946c9f | `bench/settings-apply-check.sh` (stub, 15 checks; `--real MODEL.gguf`) |
| 7c9ac98 | `docs/settings-api.md`; supervisor poll interval 0.5 s |

`serve/src/main.rs` carries only three added lines: `mod settings;`, `settings::init(&opts);` (after the `--parallel` env is
built, before the pool spawn, so `env` in GET includes `BARO_SEQS`), and the route line.

## Interface points confirmed by hand before use

| point | result | layer |
|---|---|---|
| O1 `-D` spelling of a bool build flag | `-D X=1`, `=0`, `=true`, `=false`, `=True` all read right by `get_defined_bool` (5-line probe, `mojo build` per spelling). The server's `1`/`0` goes in unchanged, no conversion in the supervisor. | real mojo build |
| O2 which duplicate `-D` wins | none: `-D X=1 -D X=2` is a compile error (`'X=2' was defined more than once`). So a saved flag must replace a profile flag of the same name; the `tools/baro` seam removes the profile's `-D KEY=...` before appending the saved ones. The design table's `pflags=${BARO_EXTRA_DFLAGS:-}` would also have been overwritten by the profile branch (`pflags=$(...)`), so the seam sits after that branch. | real mojo build, seam run on sample strings |
| O3 `/health` while loading and ready | loading: `503 {"status":"starting"}` (a slow stub engine, curl at 1.5 s and 6.5 s); ready: `200 {"status":"ok",...}` | stub engine |
| jq positional `--port` | `jq -cn '$ARGS.positional' --args x --port 8` fails ("Unknown option --port"); `--args -- x --port 8` works. The design's seam line needed the `--`. | jq 1.8.2 |
| exec from a tokio task | the pid is kept; the old engine is gone and `ss` shows no listener on 18481 at the first line of the new command; the new server binds and answers. | stub engine |

## curl transcript (stub engine, `127.0.0.1:18481`, supervisor running)

```
GET  /v1/settings           -> restart.mode relaunch, applied {"values":{"BARO_TMAX":"16384"},"args":{"--parallel":"2","--warm":"0"}},
                               env.BARO_TMAX "16384", last_error null
POST {"values":{"BARO_TMAX":"32768"},"restart":true}
                            -> 200 {"saved":{"values":{"BARO_TMAX":"32768",...},"saved_at":"2026-12-02T00:46:09Z"},
                                    "changed":["BARO_TMAX"],"restart":"scheduled"}
/health polls               -> 000 503 200            (refused, starting, ok)
GET  /v1/settings           -> saved.BARO_TMAX "32768", applied.BARO_TMAX "32768", env "32768", last_error null
POST {"values":{"BARO_TMAX":"20000"},"restart":true}   (the stand-in start refuses this value)
/health polls               -> 000 503 200
GET  /v1/settings           -> saved "32768", applied "32768", env "32768",
                               last_error "...the new settings did not come up: the server process exited\nlast 20 lines of ...log:..."
POST Origin: http://evil.example            -> 403 {"error":{"type":"bad_origin",...}}
POST Host: evil.example                     -> 403 bad_origin
POST Content-Type: text/plain               -> 415 invalid_request_error
--audio-only: GET works, restart.mode "none", POST restart:true -> 409 restart_unavailable
--host 0.0.0.0: GET write {"enabled":false,"reason":"bound to 0.0.0.0, not loopback; ..."}, POST -> 403 settings_write_disabled
```

## Claims and the layer each stands on

| claim | layer | evidence |
|---|---|---|
| GET shape, data_hash = FNV-1a 64 of the embedded bytes (independent python oracle gives the same digits) | stub engine | check log, by hand |
| every refusal of the validation table, in order, writes nothing | unit tests (9) and stub HTTP | `cargo test`, check |
| POST restart: new process, port back, saved = applied = sent, env holds the value | stub engine | check log |
| a start that does not come up is rolled back, `last_error` set, previous values running | stub engine (stand-in start that exits 1) | check log, plus a mutant start that never fails makes the check exit 1 |
| foreign Origin, rebound Host, form post refused; LAN bind refuses writes; engine-less server has mode none | stub engine and `--audio-only` (no engine) | check log |
| TERM to the first supervisor ends the whole chain and frees the port | stub engine | check log, by hand |
| BARO_TMAX 16384 -> 32768 on a real engine, read back from `/health` `limits.tmax` | REAL engine (Llama-3.2-1B Q4_K_M BARO file, spark harness, 7900 XTX) | `server-real-run.log`: `/health` limits.tmax 16384 before, 32768 after; chat at max_tokens 16000 answers 200 |
| the `tools/baro` seams (BARO_RELAUNCH export, `-D` merge, serve arguments) | BARO_RELAUNCH export read from `bash -x tools/baro serve MODEL --no-serve`; saved `-D` flags built a real engine in its own cache slot (`engine-b93f83afcdf6`, 118 s); the first apply and the 16384 -> 32768 restart ran through `tools/baro serve` in the real run | real mojo build, real engine |

## Real engine run

Model: `~/Models/llama-3.2-1b-instruct-q4_K_M/Llama-3.2-1B-Instruct-Q4_K_M-BARO-38e5113.gguf` (800 MB file, 1.85 GB pack, the
smallest BARO-baked file in `~/Models`; `docs/models.tsv` does not exist in this tree). Engines for 16384 and 32768 and the pack were
built beforehand on the CPU in an isolated `BARO_CACHE=.work/settings-cache` (dense engine: `tools/baro serve` rebuilds per
BARO_TMAX, 43 to 48 s each), so the GPU slot held no compile.

Queued as `gpu-wait run --timeout 1500 --vram 8 --mem 8 --shared -- env HOME=$HOME PATH=$PATH BARO_CACHE=... bash -c 'cd WT &&
bench/settings-apply-check.sh --real MODEL > .work/settings-apply-real.log 2>&1'`. VRAM measured before: 8.9 of 24.0 GiB used by
other jobs, so 15 GiB free; the 1B model needs well under 8. Result (full log: `docs/lanes/2026-12-02-settings/server-real-run.log`):

```
ok   the supervisor's first start answers /health ok (pid 3554559)
ok   real engine: /health limits.tmax = 16384 before the apply (the saved value, read back from the engine)
ok   POST {values, restart:true} answers 200 scheduled (changed: ["BARO_TMAX"])
ok   the port answers again from a new process (3554559 -> 3558107)
ok   real engine: /health limits.tmax = 32768 after the apply (read back from the engine, not from the value sent)
ok   real engine: a chat request with max_tokens 16000 answers 200 with content after the apply
ok   TERM to the supervisor ended the chain and freed port 18481
PASS settings-apply-check (real): 9 checks
```

First attempt, same command with `--vram 6`: the engine died with `hipErrorOutOfMemory` (512 MB request) because other shared jobs
held the card; the supervisor printed `FAIL start: ... no .prev to roll back to` and exited, as designed. The check script kept
polling `/health` for its 1500 s limit instead of stopping: fixed (it now fails at once when the supervisor is gone, commit after
7946c9f), the job was cancelled and requeued with `--vram 8`. Both runs were functional, not timed: no tok/s claim is made.
`BARO_TMAX` stayed at or above 16384 and max_tokens at 16000 in every real request.

## Behaviour the other tasks must know

- `applied` is `null` for up to half a second after `/health` says ok on a new server (the supervisor writes it when it sees the
  port answer). The page should poll `GET /v1/settings` until `applied` is not `null` (or `last_error` is set), not read it once.
- A rolled-back apply looks like a successful restart to `/health`: only `last_error` tells them apart.
- Each apply adds one idle `bash` above the server (the server execs the supervisor, which keeps its pid). TERM to the outermost
  process ends all of it.
- `settings-data.json` is embedded at build time: after the data task regenerates it, `cargo build --release --manifest-path
  serve/Cargo.toml` before the check; the check fails when the served copy differs from the file.
- The first apply on a server started by plain `tools/baro serve` works: `tools/baro serve` exports `BARO_RELAUNCH` itself.

## Deviations from the design, with the reason

- With `BARO_SETTINGS_WRITE=1` the Host-name test is skipped, `Origin == http://Host` still applies. A LAN bind could not match
  "loopback name or the bind host" (`0.0.0.0`) otherwise, which would make the switch useless.
- `FILE.prev` is an empty settings file when there was no old file, so a failed first save still has a rollback target.
- `FILE.applied` also holds the child pid; `GET` shows `applied` only when it is the server's own pid. Without it a stale file
  from an earlier server would pass as this server's state (P1).
- A dead engine does not count as busy for `engine_busy` (nothing to interrupt; a restart is the cure).
- Build values are limited to `A-Za-z0-9._/:+-` (server and supervisor): `tools/baro` splits the flag word on spaces and globs it.
- Strict body: unknown top-level fields and non-text values are 400.

## For the integrator

`git merge-tree` of this lane with `main` (lane-easy merged as 1e8602f) conflicts in `tools/baro` in two places, both plain
adjacency: keep both sides. (1) After the profile block: my five lines (`# Saved build settings ...` to `fi`) go before lane-easy's
`# A plain GGUF ...` block. (2) At the start of `serve)`: my `export BARO_RELAUNCH=...` line goes before lane-easy's brain-ask
`export BARO_NEURONS` line. `git diff $(git merge-base main HEAD) -- tools/baro | grep -c '^[+-][^+-]'` is 9; a plain
`git diff main` now also shows lane-easy's lines in reverse and is not the lane's diff. After the merge `tools/baro serve PLAIN.gguf`
gets `BARO_RELAUNCH` too (the model path is passed through unchanged); run `bench/settings-apply-check.sh` once on the merged tree.

## Open

- Not exercised: a profile (`--profile`) start with saved build flags (the merge was run on sample strings, not through a real
  profile build); a `--pack` override; the phone app and amarbaro-cua (routes are additive, no existing body changed).
- `tools/settings-check` listed the seven new names as missing until the data task added them (it has, commit 1f859af).
