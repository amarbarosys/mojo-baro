# Settings API: save and restart

How a changed setting gets from the web page to the engine. Design: `docs/design/settings-lane.md` (sections 5.1 to 5.4).
The list of settings is `serve/web/settings-data.json` (generated from `docs/settings.toml`); this page only describes the
routes, the saved file and the supervisor.

## The picture

```
page --POST /v1/settings--> baro-serve --writes--> settings.json (+ .prev at a restart: what it runs with now)
                               |  answers 200, waits 300 ms, shuts the engine down
                               v  exec (same pid)
                  tools/baro-settings.sh serve-supervised tools/baro serve MODEL ...
                               |  exports the saved values, starts tools/baro serve
                               v  polls /health until ok, writes settings.json.applied
                          new baro-serve  (failed start: keep the file as .failed, copy .prev back, start once more)
```

A server started by plain `tools/baro serve` never reads the saved file. Only the supervisor does (D5), so a benchmark run is
never changed by a file on disk. The page shows what the engine reports (`/health` `limits`), not what it sent.

## GET /v1/settings

Open, like `/health`. Fields (full example: design 5.1):

| field | meaning |
|---|---|
| `pid` | The server's process id. A restart gives a new one: the page waits for it to change before it reads the result of an apply. |
| `data_hash` | FNV-1a 64 of the embedded `settings-data.json`, 16 hex digits. The page compares it with its own copy. |
| `write` | `enabled` and a `reason` when off: a bind host that is not loopback (unless `BARO_SETTINGS_WRITE=1`), or `BARO_SETTINGS_WRITE=0`. |
| `restart` | `mode` is `relaunch` when `BARO_RELAUNCH` holds a JSON array of two or more strings, else `none` with a `reason`. A server without an engine (`--audio-only`, `--embed-only`) is always `none`. `command` is the array. |
| `file` | The saved file. |
| `saved` | `values`, `args`, `saved_at` of the file; empty maps and `null` when there is no file. |
| `applied` | What this server was started with (`values`, `args`), or `null`. It is `null` for a server that was not started by the supervisor, and for up to half a second after `/health` says ok on a new one: the supervisor writes it once the port answers. Poll until it is not `null`. |
| `last_error` | Text of `FILE.error` (why the last apply was rolled back), or `null`. |
| `env` | For every setting that is not a chat-request field: the value this process holds (what `--engine-env` sets counts); a missing key is unset. |
| `engine` | `alive`, `state`, `queue`, and from the ready line `tmax`, `kv`, `spec_k`, `seqs`, `tier`, `pack` (`null` without an engine). |

A setting marked `secret = true` in `docs/settings.toml` (a signing key, a bearer token) reads `(hidden)` in `saved`, `applied`,
`env` and in the POST answer: the route says that it is set, never what it is. The page shows a password box that starts empty;
an empty box changes nothing and "Reset to default" removes the saved value. `tools/baro-settings.sh show` prints the same mask.

## POST /v1/settings

Body (JSON, `Content-Type: application/json`):

```
{"values":{"BARO_TMAX":"32768","BARO_SPEC":null}, "args":{"--parallel":"2"}, "restart":true, "force":false}
```

Values are text; `null` removes a saved key. Top-level fields other than these four are refused. The seven steps, in order; the
first failure answers and nothing is written:

| step | refusal |
|---|---|
| write enabled | 403 `settings_write_disabled` |
| `Origin` (when sent) equals `http://` + `Host`; `Host` is a loopback name or the bind host | 403 `bad_origin` |
| `Content-Type` is `application/json`, body is a JSON object | 415 or 400 `invalid_request_error` |
| every key is a setting that is not a chat-request field and not locked; every flag is a serve argument | 400 `invalid_setting` with `key` |
| every value fits its type: int and float in `min..max`, bool is `1 0 true false` (stored as `1`/`0`), enum in `choices`, no NUL or newline, at most 4096 bytes; a build value only `A-Za-z0-9._/:+-` | 400 `invalid_setting` with `key` |
| `restart` and mode `none` | 409 `restart_unavailable` |
| `restart` while one is under way | 409 `restart_pending` |
| `restart`, engine busy or queue not empty, `force` not true | 409 `engine_busy` |
| with `restart`: write `FILE.prev` (the rollback target); then `FILE` (temp file, rename, mode 600) | 500 `settings_write_failed` |

Answer 200: `{"saved":{...},"changed":["BARO_TMAX"],"dropped":[],"restart":"scheduled"|"not_requested"}`. Errors use the shape of the
other routes: `{"error":{"message","type","code"}}`, plus `key` for a refused setting.
A request that changes nothing writes no `FILE` but still restarts when asked: `{"restart":true}` alone applies values that were
saved earlier (the page offers "Restart to apply" for them).
`dropped` names keys of the old file that this build would refuse (gone from the list, locked since, a request field): a save
removes them, so the supervisor never meets one in a file the server wrote.

The rollback target is not "the file before the last save". It is what the server runs with at the moment of the apply: its
`FILE.applied`, or an empty settings file for a server the supervisor did not start. So a bad value that was saved without a
restart and applied later still rolls back to a configuration that ran.

With `BARO_SETTINGS_WRITE=1` on a network bind, `Host` may also be an IP literal or this machine's own name (also with
`.local`): the browser reaches the box by an address the bind host `0.0.0.0` does not name. Any other name is refused, so a
DNS-rebinding page fails here too. `Origin` must still equal `Host`.

## The saved file

`$BARO_SETTINGS_FILE`, default `${XDG_CONFIG_HOME:-$HOME/.config}/baro/settings.json`:
`{"version":1,"saved_at":"...","values":{"KEY":"text"},"args":{"--flag":"text"}}`. Side files:

| file | content |
|---|---|
| `FILE.prev` | The rollback target of the apply under way: what the server ran with, plus its `"pid"`. Written by the server when a restart is scheduled, used only by a supervisor that runs under that pid, removed when the start is decided. |
| `FILE.applied` | The file the running server was started with, plus `"pid"`. `GET` shows it only when the pid is the server's own. |
| `FILE.error` | Why the last apply was rolled back: the reason and the last 20 lines of the log. Removed when the next start begins. |
| `FILE.failed` | The settings that did not come up, kept so they can be read and fixed. Removed when the next start begins. |
| `FILE.log` | Output of the last supervised start. |

## The supervisor

```
tools/baro-settings.sh serve-supervised CMD ARG...   e.g. tools/baro-settings.sh serve-supervised tools/baro serve MODEL.gguf --port 8080
tools/baro-settings.sh show                          saved values with their kind, or "no saved settings"
```

`serve-supervised`: reads the file and `serve/web/settings-data.json`; a key that is not a setting, a request field or locked is
`FAIL key: ...`. Build settings become one `-D KEY=VALUE` each in `BARO_EXTRA_DFLAGS` (tools/baro puts them where a profile's
`[build]` flags go, gives the engine its own cache slot, and drops a profile flag of the same name: a duplicate `-D` is a Mojo
error). Every other kind is exported. Serve arguments go to `BARO_SERVE_ARGS_JSON` (a bool set to `1` is the bare flag).
It exports `BARO_RELAUNCH` (this same command) and `BARO_SETTINGS_FILE`, starts `CMD ARG...` in its own session, and polls
`http://${BARO_HOST:-127.0.0.1}:PORT/health` every half second until `status` is `ok` and the process on the port is the child
(`BARO_APPLY_TIMEOUT_S`, default 900). On success it writes `FILE.applied`. On a failed apply (a `FILE.prev` that names the
supervisor's own pid exists) it writes `FILE.error`, keeps the file as `FILE.failed`, copies `FILE.prev` over `FILE` and starts
once more; a second failure is `FAIL rollback: ...`, exit 1. A start from a terminal that fails is `FAIL start: ...`, exit 1,
and the saved file stays as it is: nothing is rolled back that no apply changed. TERM or INT goes to the child's process group.

The server `exec`s the supervisor at a restart, so the pid is kept and each apply leaves one idle `bash` layer above the new
server (a nested chain; TERM to the outermost ends all of it). The supervisor's command line holds `tools/baro` and `serve`, so
`face/stop-engine.sh` still accepts the pid.

`tools/baro serve` sets `BARO_RELAUNCH` itself (the supervisor command for this model, port, profile, template and pack), so a
page on a server started by plain `tools/baro serve` can already apply: the first apply turns it into a supervised one.

## Start by hand with the saved settings

```
tools/baro-settings.sh serve-supervised tools/baro serve MODEL.gguf --port 8080
```

Without the supervisor the file is ignored. To look at it: `tools/baro-settings.sh show`.

## Safety model

- The route sets only keys of the embedded list: no free environment name, so no `LD_PRELOAD`. Locked keys are refused: the
  launcher's own (`BARO_RELAUNCH`, `BARO_EXTRA_DFLAGS`, `BARO_SERVE_ARGS_JSON`, `BARO_PACK`), the ones that steer this route
  (`BARO_SETTINGS_FILE`, `BARO_SETTINGS_WRITE`, and `BARO_WEB_DIR`, which serves a whole folder to any client), and the build
  flags derived from the model file. The owner sets those in the shell that starts the server.
- The list does hold settings that name a program or a library the server runs (`BARO_WHISPER_BIN`, `BARO_TTS_BIN`,
  `BARO_GPU_WAIT`, `BARO_SHIM_LIB`, ...). Whoever may write settings may therefore run a program as the server's user. On a
  loopback bind that is the owner. `BARO_SETTINGS_WRITE=1` on a network bind gives it to that network: there is no key on this
  route.
- Values never pass through a shell parser: the supervisor reads them from the file with `jq -r`, one key at a time, and exports them.
- The restart command comes only from the launcher's environment. No request field reaches a command line.
- A cross-site page cannot post: the body must be `application/json` (a simple form post is 415), the server sends no CORS header,
  `Origin` must equal `Host`, and a rebound `Host` is refused.
- A LAN-bound server refuses writes unless the owner sets `BARO_SETTINGS_WRITE=1`. `GET` stays open like `/health`.
- `FILE.prev` and `FILE` are written through a temp file and renamed at mode 600; two posts never interleave.
- `GET` is open, so it never returns a secret: a `secret` setting reads `(hidden)` in every answer. Its value lives only in the
  saved file (mode 600) and in the process environment. A POST that sends the mask as a value is refused.

## Check

`bench/settings-apply-check.sh` (stub engine, CPU, ports 18481 and 18482) and `bench/settings-apply-check.sh --real MODEL.gguf`
(under `gpu-wait run`; `BARO_TMAX` 16384 to 32768 read back from `/health` `limits.tmax`). Rebuild `baro-serve` after any change to
`serve/web/settings-data.json`: the list is embedded at build time, and the script fails when the served copy differs from the file.
