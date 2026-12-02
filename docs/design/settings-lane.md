# Lane settings: every setting explained, every setting in the GUI

Design for lane `lane-settings` (worktree `../mojo-baro-lanes/settings`), written 2026-12-02 from the tree at `652dcfd`.
Builders read this file, their brief and the common rules. Line numbers are those of `652dcfd`; address lines by pattern after any edit.

Owner ask: "inside mojo-baro every setting is explained in short (what it does) and ALL settings are available in the GUI; docs in
order; the mojo-baro skill in order."

## 1. What is true today (read this session)

| fact | where |
|---|---|
| 238 `[[setting]]` and 8 `[[preset]]` tables; every setting has `summary` and `help`; 60 summaries are longer than 110 characters | `docs/settings.toml` (3595 lines, 124,647 bytes) |
| groups: engine 164, model 33, front 22, sampling 17, tools 2; kinds: env 151, build 44, server-env 25, request 14, shell 3, external 1 | same file, counted with grep |
| a second list with its own schema, read by `tools/profile.mojo` for profiles; holds a finer `group` (serving, memory, speed, speculation, tier, state, debug, test, build, ...) | `docs/settings-template.toml` |
| the gate scans only `getenv("BARO_`, `get_defined_*["BARO_` in `.mojo` under serve kernels tools, `env::var("BARO_` in `serve/src/*.rs`, `$BARO_` in `tools/baro` | `tools/settings-check.mojo:66-85`, `tools/settings-check.py:18-28` |
| the audit scans wider (any quoted name after a call parenthesis, `-D`, `$`; serve kernels tools face embed cpu) and lists 38 names the code reads that have no entry | `tools/operate-audit.mojo:88-101`, `docs/OPERATE-AUDIT.md` section 4 |
| the "in GUI?" column of the settings table is a formula on `group`, not a read of any GUI; group `tools` gives MISSING (2 rows) | `tools/operate-audit.mojo:75-85`, `:167` |
| 16 capability rows and 13 flag rows say MISSING; the text is hand-written in the `gui` field | `docs/operate-capabilities.toml:10`, 34 `[[capability]]`, 18 `[[flag]]` |
| the web page has a hand-written sheet with 15 controls; it sends them on every chat request; none comes from `docs/settings.toml` | `serve/web/index.html:47-123`, `serve/web/app.js:6-12`, `:281-299`, `:417-445` |
| the web page calls `/api/models`, `/api/status`, `/api/load`, `/api/stop`; baro-serve has none of these routes (the Load button gets 404) | `serve/web/app.js:150`, `:179`, `:215`, `:244`; route table `serve/src/main.rs:314-365` |
| web files are embedded at compile time, exact match table | `serve/src/web.rs:16-45`, `:51-56` |
| the service worker caches the shell cache-first under one name | `serve/web/sw.js:3-11`, `:30-46` |
| baro-serve has no settings route and no restart path. The engine is spawned once in `main`; it inherits the server's environment, `--engine-env` goes on top | `serve/src/main.rs:264`, `serve/src/engine.rs:154-166` |
| `EnginePool::shutdown` exists | `serve/src/engine.rs:452` |
| while a server loads, `/health` answers 503 with `{"status":"starting"}` | `serve/src/early.rs:24` |
| the real start path is `tools/baro serve MODEL [--port N] [--profile NAME] [--chat-template-file F] [--rebuild]`; it builds the engine, turns a profile `[build]` section into `-D` flags (`pflags`), gives an engine built with flags its own cache slot, rebuilds a dense engine when `BARO_TMAX` differs from the baked one, then `exec`s baro-serve | `tools/baro:129-141`, `:156-176`, `:316-319`, `:329-337`, `:379`, `:385`, `:495-499` |
| the face restarts through `env KEY='v' tools/baro serve MODEL --port N`; a build flag passed this way does nothing (ledger 2026-11-14) | `face/apply.mojo:131-145`; `~/Brain/SINDEX/mojo-baro.md` |
| the face shows groups sampling, engine, model, front; group `tools` has no tab | `face/settings.mojo:12-21`, `:159`; `face/widgets.mojo:24-25` |
| the face stop script accepts a pid only when its command line holds `tools/baro` and `serve`, or `/baro-serve ` | `face/stop-engine.sh:8` |
| ci: settings-check with two falsifiers, operate-audit-check, an inline Python check of repo paths cited in top-level docs | `tools/ci-checks.sh:181-196`, `:201-219` |
| the README "Configuration" table is generated from the summaries of basic, non-request settings; a changed summary makes `settings-check` report it stale | `tools/settings-check.mojo:108-114`, `:267` |
| docs: 388 `.md` files (36 top level), 64 relative markdown links, 21 broken (17 in `docs/lanes/*.codex.md` and `*.agy.md`, 3 in `docs/plans/`, 1 false hit in `BASELINE.md` inside code); no `docs/README.md`, no `docs/archive/` | counted with a one-off Python oracle, not committed |
| skill: `.claude/skills/mojo-baro` -> `~/Brain/Skills/own/mojo-baro` (`SKILL.md`, `rules.md`). Dead paths: `~/Brain/Skills/own/rdna4-port/SKILL.md`, `~/Brain/Skills/own/rdna4-isa/SKILL.md`, `serve/front/test_text` (a build output, not a file). Stale text: "P1-P20" (the file has P1 to P34) | `readlink -f`, path scan |
| `~/Brain/Skills/own/mojo-baro-operate` -> this repo's `skills/mojo-baro-operate`; its `references/capabilities.md` is generated | `tools/operate-audit.mojo:227` |
| vendored Mojo packages at repo root: `toml/` (parser), `json/` (value, parser, serializer) | `toml/parser.mojo`, `json/value.mojo` |

Live services checked 2026-12-02 01:14: no LLM baro-serve runs (ports 8080 and 8094 closed). `baro-embed.service` is in a restart loop
(its binary `~/.cache/baro/embed/baro-serve` is missing; not this lane's work, reported to the owner). gpu-wait answers; VRAM 1.9 of 24.0 GiB used.
The codebase-memory graph (port 9749) and a browser debug port (9333) are up.

Other lanes: `lane-easy` (197535b) rewrites `README.md`, adds `GUIDE.md`, adds two settings (`BARO_HOST`, `BARO_MODELS`) and 96 lines to
`tools/baro`. `lane-xfuse` adds a Fuse panel to `serve/web`. Both merge after or beside this lane, so this lane keeps edits to
`tools/baro`, `serve/web/index.html` and `serve/web/app.js` small and puts new logic in new files.

## 2. Decisions

D1. `docs/settings.toml` stays the single source. One Mojo generator (`tools/settings-gui.mojo`) writes `serve/web/settings-data.json` from
`docs/settings.toml`, `docs/settings-template.toml` (for `section`) and `docs/operate-capabilities.toml` (flags, capabilities, serve args).
The web page, baro-serve (validation) and the supervisor script all read that one JSON file. Nothing else lists settings.

D2. "In GUI?" becomes an observed value. `tools/operate-audit.mojo` reads `serve/web/settings-data.json`: a setting row reads
`yes: web <tab> tab; face <tab> tab` when its key is in the JSON, else `MISSING`. `--check` fails on any `MISSING` in any of the three
tables and on a non-empty "read by the code, not documented" list. Capability and flag rows keep a hand-written `gui` field; it must start
with `yes` and name a tab that exists in the JSON (`tabs[].title`).

D3. Three words for a row that is in the GUI, so the column stays honest:
`yes (control)` the GUI sets it; `yes (shown, read-only: REASON)` the GUI shows and explains it and says how to change it (a build of
another program, a CLI-only command, a value taken from the model file). The lane report counts both kinds.

D4. Apply path = save file + supervised relaunch through `tools/baro serve`. baro-serve never rebuilds an engine itself and never swaps
its pool in place (21 call sites of `app.engine` in `main.rs`; another lane edits that file). On Apply the server saves, answers, shuts
its pool down and `exec`s the supervisor command it was given at start. The supervisor exports the saved values, adds `-D` flags for
build settings, starts `tools/baro serve`, waits for `/health` = ok, and rolls back to the previous file when the new one does not come
up. A server that was not started through `tools/baro` can save but not restart (mode `none`, the GUI shows the command to run).

D5. No hidden state for benches. A plain `tools/baro serve MODEL` never reads the saved file. Only
`tools/baro-settings.sh serve-supervised ...` does (the GUI path, or the owner by hand). P1 of `bench/PROTOCOL-RULES.md` holds: the GUI
shows the engine's own read-back (`/health` limits), not the value it sent.

D6. The README table is not regenerated in this lane (`README.md` belongs to lane-easy). After summaries change, `.work/settings-check`
reports exactly one problem, `README.md settings table is stale`. That is the expected state in the lane. The merge step runs
`.work/settings-check --readme` on the merged tree. No builder runs `--readme`.

D7. The web GUI keeps the page's own colour tokens (`serve/web/app.css:1-19`). A change to the house style is a taste call for the owner.

## 3. File layout

```
docs/settings.toml                  source of every setting                     task data
docs/settings-template.toml         profile schema, same keys                   task data
tools/settings-check.mojo / .py     gate of both files, wider scan              task data
tools/settings-gui.mojo             generator + --check                         task tooling   (new)
serve/web/settings-data.json        generated; seed committed with this doc     task tooling
tools/operate-audit.mojo, docs/operate-capabilities.toml, docs/OPERATE-AUDIT.md task tooling
tools/ci-checks.sh                  all new ci steps                            task tooling
face/settings.mojo, face/settings_test.mojo                                      task tooling
serve/src/settings.rs               GET/POST /v1/settings                        task server    (new)
serve/src/main.rs, serve/src/web.rs route, init call, asset table               task server
tools/baro                          two seams, about 6 lines                    task server
tools/baro-settings.sh              supervisor                                  task server    (new)
bench/settings-apply-check.sh       real HTTP check, stub and real engine       task server    (new)
docs/settings-api.md                the two routes and the file formats         task server    (new)
serve/web/settings.js, settings.css the generated settings UI                   task gui       (stubs committed with this doc)
serve/web/index.html, app.js, sw.js mount, request body, cache                  task gui
docs/README.md, docs/archive/       index, moved stale docs                     task docs      (new)
tools/docs-check.mojo               links, index, skill paths                   task docs      (new)
~/Brain/Skills/own/mojo-baro/       the skill                                   task docs
skills/mojo-baro-operate/SKILL.md, references/settings.md                        task docs
docs/lanes/2026-12-02-settings/<task>.md   one report per task                  each task
```

Seeds committed with this doc: `serve/web/settings-data.json` (all 238 settings, made by the oracle in appendix A; task tooling replaces it
with the generator's output), `serve/web/settings.js` and `serve/web/settings.css` (one-line stubs so `include_bytes!` compiles from the
first minute; task gui replaces them).

## 4. Data format: `serve/web/settings-data.json`

One JSON object. Array items one per line. Key order as below. Strings are the TOML text; `default` is always a string or null.

```
{"version":1,
"generated_by":"tools/settings-gui.mojo",
"tabs":[{"id":"sampling","title":"Chat request","groups":["sampling"]},{"id":"engine","title":"Engine","groups":["engine"]},
        {"id":"model","title":"Model","groups":["model"]},{"id":"front","title":"Server","groups":["front"]},
        {"id":"tools","title":"Tools","groups":["tools"]},{"id":"launch","title":"Launch","groups":[]},
        {"id":"capabilities","title":"Capabilities","groups":[]}],
"settings":[
{"key":"BARO_TMAX","group":"engine","section":"memory","label":"...","type":"int","kind":"env","default":"16384","min":16384,"max":262144,
 "choices":[],"restart":true,"level":"basic","status":"stable","lock":"","models":["qwen35"],"path":null,"wire":"","summary":"...","help":"..."},
{"key":"sampling.temperature",...,"kind":"request","path":["temperature"],"wire":"scalar",...}
],
"presets":[{"name":"Fast","group":"speed","summary":"...","values":{"BARO_SPEC":"true","BARO_TMAX":"16384"}}],
"serve_args":[{"flag":"--parallel","type":"int","min":1,"max":null,"summary":"..."}],
"flags":[{"tool":"baro-serve","flag":"`--engine PATH`","meaning":"...","setting":"","gui":"yes (shown, read-only: ...)"}],
"capabilities":[{"id":"chat","name":"...","enable":"...","default":"...","best":"...","status":"WORKS","gui":"yes ...","check":"...","source":"...","settings":["sampling.max_tokens"]}]
}
```

Field rules:

| field | rule |
|---|---|
| `default` | absent in TOML -> `null`; bool -> `"true"`/`"false"`; int and float -> the number as text; string as is (same rule as `face/settings.mojo:24-34`) |
| `min`, `max` | JSON number or `null` |
| `section` | `[settings.KEY].group` of `docs/settings-template.toml`, `""` when the key is not there (request and shell kinds) |
| `lock` | new optional TOML field. `""` = editable. `"model-shape"` = taken from the model file by `tools/baro` (`shape_dflags`, `tools/baro:181`), `"launcher"` = chosen by the launcher (pack, port, relaunch command). A locked setting is shown, explained, and refused by the server |
| `path` | request kind only: the JSON path of the field in the chat request body. `sampling.X` -> `["X"]`; `request.X` -> `["X"]`; any other dotted key -> its segments (`chat_template_kwargs.enable_thinking` -> two segments). `null` for every other kind |
| `wire` | request kind only: `scalar` (number, bool or string as typed), `csv-list` (comma-separated text -> JSON array of strings; empty -> field left out), `json` (text parsed as JSON; empty -> field left out), `json-schema` (text parsed as a schema and wrapped as `{"type":"json_schema","json_schema":{"name":"response","schema":S}}`, the shape `serve/web/app.js:297` sends today). New optional TOML field, default `scalar` |
| `tabs` | fixed list in the generator; a settings group that no tab lists is a generator error (`FAIL tabs: group X has no tab`) |
| `serve_args` | from new `[[serve_arg]]` tables in `docs/operate-capabilities.toml` (fields `flag`, `type` = int, bool or path, optional `min`, `max`, `summary`). The seven in the seed are the baro-serve flags `tools/baro serve` can carry (D4) |

Generator CLI (same shape as `tools/operate-audit.mojo:209-239`):

```
mojo build tools/settings-gui.mojo -I . -o .work/settings-gui
.work/settings-gui                    write serve/web/settings-data.json, print `wrote ... (N settings, P presets, F flags, C capabilities)`
.work/settings-gui --check            exit 1 with `FAIL stale: ...` when the file differs from a fresh render; `PASS settings-gui: N settings`
.work/settings-gui --root DIR [--check]   another tree (for the falsifier)
```

## 5. Server interface (task server)

New module `serve/src/settings.rs`. `main.rs` gets three small edits: `mod settings;` (near `serve/src/main.rs:13-30`), one call
`settings::init(&opts)` after `parse_opts` (before `serve/src/main.rs:264`), one route line in the table
(`.route("/v1/settings", get(settings::get).post(settings::post))`, `serve/src/main.rs:314-365`). The handlers take `State<Shared>` for
the engine words and `EnginePool::shutdown`. The data is `include_str!("../web/settings-data.json")`, parsed once.

`serve/src/web.rs`: three more rows in `ASSETS` (`settings.js`, `settings.css`, `settings-data.json` as `application/json`).
When `BARO_WEB_DIR` is set, `index` and `asset` read the file from that directory at request time (dev mode for task gui: edit and reload,
no cargo build); a path with `..` or an absolute path is 404; a file that is not there falls back to the embedded table.

### 5.1 `GET /v1/settings`

```
{"version":1,
 "data_hash":"9f3c...",                      FNV-1a 64 of the embedded settings-data.json, 16 hex digits (the page compares its own copy)
 "write":{"enabled":true,"reason":""},
 "restart":{"mode":"relaunch","reason":"","command":["/repo/tools/baro-settings.sh","serve-supervised","/repo/tools/baro","serve","/m.gguf","--port","8080"]},
 "file":"/home/u/.config/baro/settings.json",
 "saved":{"values":{"BARO_TMAX":"32768"},"args":{"--parallel":"4"},"saved_at":"2026-12-02T01:00:00Z"},
 "applied":{"values":{...},"args":{...}},      FILE.applied, null when this server was not started by the supervisor
 "last_error":null,                            text of FILE.error, null when absent
 "env":{"BARO_TMAX":"32768","BARO_SPEC":"1"},  for every non-request key of the data: the value this process holds (--engine-env on top); absent = unset
 "engine":{"alive":true,"state":"idle","queue":0,"tmax":32768,"kv":"f32","spec_k":2,"seqs":1,"tier":null,"pack":"..."}}
```

`restart.mode` is `relaunch` when `BARO_RELAUNCH` holds a JSON array of at least two strings, else `none` with a reason
(`started without tools/baro serve`). `write.enabled` is false with a reason when the bind host is not loopback (`127.0.0.1`, `::1`,
`localhost`) and `BARO_SETTINGS_WRITE` is not `1`, or when `BARO_SETTINGS_WRITE=0`.

### 5.2 `POST /v1/settings`

Request: `{"values":{"KEY":"text"|null,...},"args":{"--flag":"text"|null,...},"restart":true|false,"force":false}`.
`null` removes a saved key. Steps, in this order; the first failure answers and nothing is written:

| step | failure |
|---|---|
| 1. write enabled | 403 `settings_write_disabled` |
| 2. `Origin`, when present, equals `http://` + the `Host` header; `Host` is a loopback name or the bind host | 403 `bad_origin` |
| 3. every key is in the data, its kind is env, server-env, external, shell or build, `lock` is empty; every flag is a `serve_args` flag | 400 `invalid_setting` with `key` and `message` (a request-kind key says "request field: set it per chat") |
| 4. every value fits its type: int and float parse and sit in `min..max`; bool is one of `1 0 true false` and is stored as `1` or `0`; enum is one of `choices`; string and path hold no NUL and no newline, at most 4096 bytes | 400 `invalid_setting` |
| 5. `restart` true and `restart.mode` is `none` | 409 `restart_unavailable` |
| 6. `restart` true, the engine is not idle or its queue is not empty, `force` not true | 409 `engine_busy` |
| 7. write `FILE.prev` (copy of the old FILE when one exists), then FILE through a temp file and rename, mode 600, parent directory created | 500 `settings_write_failed` |

Answer 200: `{"saved":{...},"changed":["BARO_TMAX"],"restart":"scheduled"|"not_requested"}`. Error body: the shape the other routes use,
`{"error":{"message":"...","type":"invalid_setting","key":"BARO_TMAX"}}`.

When scheduled, a task waits 300 ms (the answer leaves), awaits `app.engine.shutdown()`, then replaces the process with the
`BARO_RELAUNCH` command (`std::os::unix::process::CommandExt::exec`, environment unchanged). The command comes only from the launcher's
environment; no request field reaches the command line or the environment of that exec.

Safety model: the route sets only keys of the embedded list (no arbitrary environment name, so no `LD_PRELOAD`); values never pass
through a shell (the supervisor exports them with `export "$k=$v"` from `jq -r`, one key at a time); a JSON body is required (axum's
`Json` extractor), which makes a cross-origin browser request preflight, and the server sends no CORS header, so another site cannot
post; a LAN-bound server refuses writes unless the owner set `BARO_SETTINGS_WRITE=1`. `GET` stays open like `/health`.

### 5.3 Saved file

`FILE` = `$BARO_SETTINGS_FILE`, default `${XDG_CONFIG_HOME:-$HOME/.config}/baro/settings.json`:
`{"version":1,"saved_at":"...","values":{"KEY":"text"},"args":{"--flag":"text"}}`. Values are the text that goes into the environment
or after `-D KEY=`. Beside it: `FILE.prev` (previous content), `FILE.applied` (what the running server was started with), `FILE.error`
(why the last apply was rolled back), `FILE.log` (output of the last supervised start).

### 5.4 Supervisor `tools/baro-settings.sh` (new) and the two seams in `tools/baro`

```
tools/baro-settings.sh serve-supervised CMD ARG...    CMD ARG... = the plain start, e.g. /repo/tools/baro serve /m.gguf --port 8080
tools/baro-settings.sh show                           saved values with kind, one per line; exit 0 with "no saved settings" when none
```

`serve-supervised`: (1) read FILE and `serve/web/settings-data.json` beside the script; an unknown key is `FAIL key: K is not a setting`.
(2) kind build -> one `-D K=V` in `BARO_EXTRA_DFLAGS`; other kinds -> `export K=V`; args -> `BARO_SERVE_ARGS_JSON` (a JSON array of
strings; a bool arg set to 1 gives the bare flag). (3) export `BARO_RELAUNCH` = this same command as a JSON array, and
`BARO_SETTINGS_FILE`. (4) start `CMD ARG...` as a child with its output also in `FILE.log`; poll `http://HOST:PORT/health` once a second
(PORT from `--port` in the arguments, default 8080; HOST from `BARO_HOST`, default 127.0.0.1) until `.status == "ok"`; stop waiting when
the child exits or after `BARO_APPLY_TIMEOUT_S` (default 900). (5) on success copy FILE to `FILE.applied`, remove `FILE.error` unless
this start is the rollback. (6) on failure, when `FILE.prev` exists and this start is not already the rollback: write `FILE.error`
(reason and the last 20 lines of `FILE.log`), copy `FILE.prev` over FILE, go to (1) once. A second failure is
`FAIL rollback: ...`, exit 1. (7) wait for the child; forward TERM and INT to its process group; exit with its code.
Script rules: `set -euo pipefail`, `FAIL <step>: <reason>`, no `cmd | grep -q` (a hit kills the pipe under pipefail).
Its command line holds `tools/baro` and `serve`, so `face/stop-engine.sh:8` still accepts the pid.

Seams in `tools/baro` (all of them; lane-easy edits the same file):

| line today | change |
|---|---|
| `tools/baro:156` `penv=""; pflags=""; ...` | `pflags=${BARO_EXTRA_DFLAGS:-}`: saved build settings go where profile `[build]` flags go, so the engine gets its own cache slot (`tools/baro:316-319`) and both build lines pick them up (`:379`, `:385`) |
| `tools/baro:495` and `:588` `server_args=(...)` | append the strings of `BARO_SERVE_ARGS_JSON` when set (`mapfile -t` from `jq -r '.[]'`) |
| in `serve)` after the option parse | `export BARO_RELAUNCH=${BARO_RELAUNCH:-$(jq -cn '$ARGS.positional' --args "$here/tools/baro-settings.sh" serve-supervised "$here/tools/baro" serve "$model" --port "$port" ...)}` with `--profile`, `--chat-template-file`, `--pack` added only when the caller gave them |

New names the code reads (task data adds the entries; kinds fixed here):

| name | kind | type | default | read by |
|---|---|---|---|---|
| `BARO_SETTINGS_FILE` | server-env | path | unset (`~/.config/baro/settings.json`) | `serve/src/settings.rs`, `tools/baro-settings.sh` |
| `BARO_SETTINGS_WRITE` | server-env | bool | unset (on for a loopback bind, off otherwise) | `serve/src/settings.rs` |
| `BARO_RELAUNCH` | server-env | string | unset | `serve/src/settings.rs`; written by `tools/baro`, `tools/baro-settings.sh`; `lock = "launcher"` |
| `BARO_WEB_DIR` | server-env | path | unset | `serve/src/web.rs`; status experimental |
| `BARO_EXTRA_DFLAGS` | shell | string | empty | `tools/baro`; `lock = "launcher"` |
| `BARO_SERVE_ARGS_JSON` | shell | string | empty | `tools/baro`; `lock = "launcher"` |
| `BARO_APPLY_TIMEOUT_S` | shell | int | 900 | `tools/baro-settings.sh` |

Open interface points; confirm each by hand before coding it (never guess):

- O1: the `-D` spelling a `get_defined_bool` flag accepts (`=true`, `=1`, or both). Probe: a 5-line Mojo file built twice. The server
  stores bools as `1`/`0`; if a build flag needs `true`/`false`, the supervisor converts for kind build and type bool.
- O2: which `-D` wins when a profile and the saved file set the same name (`$dflag $pflags` order, `tools/baro:379`, `:385`). Probe the same way.
- O3: the `/health` body while loading and after (`serve/src/early.rs:24`, `serve/src/main.rs:490-510`): read, then curl a started server.

## 6. Web GUI (task gui)

Files: `serve/web/settings.js` and `settings.css` hold all of it. `index.html`: one `<link>`, one `<script defer>` before `app.js`
(`serve/web/index.html:125`), and the body of the sheet (`:47-123`) replaced by `<div id="settings-root"></div>` inside the same
`#settings-backdrop` (ids `settings-btn`, `settings-backdrop` stay; `app.js:42-46` reads them). `app.js`: the fifteen hand-written
fields go; the request body becomes `{messages, stream:true, ...BaroSettings.requestBody()}` (`:281-299`); `openSettings` and
`closeSettingsAndSave` (`:417-445`) call `BaroSettings.open()` and `BaroSettings.close()`. Server address, system prompt and Clear
conversation move to a "This device" tab that `settings.js` draws (they are browser state, not settings).

`window.BaroSettings`: `open()`, `close()`, `requestBody()` (object built from the stored request values through `path` and `wire`),
`selfCheck()` -> `{settings:{rendered,expected}, serve_args:{...}, flags:{...}, capabilities:{...}, missing:[keys]}`.

Behaviour:

- Data: fetch `/web/settings-data.json`, then `GET /v1/settings`. A server without the route (older binary) leaves request fields
  working and shows engine and server settings read-only with the reason.
- Tabs from `tabs[]`, plus "This device". Search box over key, label, summary and help, across every tab and level, with a count.
  "Show advanced" toggle (stored per browser); search ignores the toggle so every setting can be found. Status chips: stable,
  experimental, bench-only. The Engine tab has section chips from `section`.
- Row: label, key in mono, the summary as visible text (never only a tooltip), the control for the type (bool switch, int and float
  number input with min and max, enum select, string and path text input, `json` and `json-schema` textarea), the default, a reset
  link, badges: status (experimental, bench-only), `restart needed` for every key with `restart = true`, `locked` with the reason,
  `saved, not applied` when `saved.values[key]` differs from `applied.values[key]`. Expand shows `help` and `models`.
- Request kind: live per chat. Stored in `localStorage` key `baro.settings.v4` (`{request:{key:text}}`; `v3` values are migrated once).
  A field is sent only when the user set it, except `sampling.temperature` (0.7) and `sampling.max_tokens` (16000), which keep today's
  client defaults (`serve/web/app.js:8-9`).
- Other kinds: a change is staged. A sticky bar shows `N changes, M need a restart` with `Apply and restart`, `Save only`, `Discard`.
  Apply posts once, then polls `/health` each second: connection refused -> "restarting", 503 -> the phase word, 200 -> read
  `GET /v1/settings`; `last_error` non-null -> a red banner "apply failed, rolled back" with the text; else a line with the engine
  read-back (`tmax`, `kv`, `spec_k`, `seqs`). 409 `engine_busy` offers "restart anyway" (`force`). Mode `none` or writes disabled:
  the buttons are disabled and the reason and the command are shown.
- Launch tab: `serve_args` as controls (saved under `args`), then every `flags[]` row with its meaning; a row with `setting` links to
  that setting. Capabilities tab: every `capabilities[]` row (name, status word, how to turn it on, best standard, check), its
  `settings` as links that jump to the control. Presets: a strip on the first tab; a preset stages its values.
- `data_hash` of `GET /v1/settings` differs from the hash of the fetched JSON -> refetch with `cache: "reload"` once.
- `sw.js`: new cache name, the two new shell files in `SHELL`, `/web/settings-data.json` served network-first with the cache as
  fallback (a new server binary must not show an old list).
- No `BARO_` literal in `settings.js`, `index.html` or `app.js`: keys come from the data (ci greps this).
- Accessibility (design-hub): every input has a bound label, everything is reachable by keyboard with a visible `:focus-visible`,
  targets 44 px, text contrast at least 4.5:1 on the existing tokens, no motion needed.

## 7. Audit, ci, face (task tooling)

- `tools/operate-audit.mojo`: replace `gui_of` (`:75-85`) by a lookup in `serve/web/settings-data.json` (D2); section 2 header text
  names the web GUI and the face; `--check` fails on `MISSING` anywhere and on a non-empty undocumented list. `docs/operate-capabilities.toml`:
  all 34 + 18 `gui` fields rewritten to the D3 vocabulary, checked against what task gui builds (section 6), plus the `[[serve_arg]]`
  tables. `tools/operate-audit-check.sh`: one more planted defect (a key removed from a copy of the JSON must fail).
- Face: group `tools` is shown on the Front tab (`face/settings.mojo:159`), a test in `face/settings_test.mojo` asserts that every
  group of `docs/settings.toml` maps to a tab. The face rule in the audit mirrors that function.
- `tools/ci-checks.sh`, new steps after the operate-audit step (`:195-196`), each with the file's `step/ok/bad` helpers:
  1. `settings-gui --check`, and a falsifier: a copy of the tree's three inputs with one summary changed must print `FAIL stale`.
  2. no hard-coded keys: `grep -nE 'BARO_[A-Z0-9_]+' serve/web/settings.js serve/web/index.html serve/web/app.js` prints nothing.
  3. `serve/src/web.rs` lists `settings.js`, `settings.css`, `settings-data.json`; `serve/web/sw.js` names the first two in `SHELL`.
  4. `bash -n tools/baro-settings.sh` and `tools/baro-settings.sh show` exits 0 with `BARO_SETTINGS_FILE` pointing at a missing file.
  5. docs: `mojo build tools/docs-check.mojo -I . -o .work/docs-check`, then `.work/docs-check links`, `.work/docs-check index --check`,
     `.work/docs-check skill skills/mojo-baro-operate/SKILL.md`, and `.work/docs-check skill ~/Brain/Skills/own/mojo-baro/SKILL.md`
     (skipped with a printed SKIP when `~/Brain` is absent, as on CI runners).

## 8. Settings content (task data)

- Summary rule, enforced by `tools/settings-check.mojo` for settings and presets: at most 110 characters; one plain phrase that says
  what the setting does; no backtick, no `...`, no date, no file path, no receipt number (those live in `help`); a term of art is
  glossed in the same line or replaced (KV cache = "the model's memory of the conversation"; speculative decode = "guess several tokens,
  keep the checked ones"; MoE; megakernel; prefill; tier).
- Defaults: for every non-request key, the default at the read site is compared with the TOML (`docs/lanes/2026-12-02-settings/defaults.tsv`:
  key, TOML default, code default, file:line, verdict). A script lists candidates; every mismatch is read by hand and fixed or explained.
- Scan: `code_names` (`tools/settings-check.mojo:66-85`) and `tools/settings-check.py:18-28` take the audit's wider scan
  (`tools/operate-audit.mojo:88-101`), so the two gates and the audit agree on what "read by the code" means. Kinds: a name read in
  `serve/src/**/*.rs` is server-env; in a `.mojo` through `getenv` is env; through `get_defined_*` or only as `-D` is build; only in
  shell scripts is shell.
- New entries: the 38 names of `docs/OPERATE-AUDIT.md` section 4 (audio `BARO_WHISPER_*`, `BARO_TTS_*`, `BARO_GPU_WAIT`; vision
  `BARO_MMPROJ`, `BARO_MTMD_EMBED`, `BARO_TEXT_GGUF`, `BARO_IMAGE_MAX_TOKENS`, `BARO_VISION_DIR`; router `BARO_ROUTER_*`; `BARO_THREADS`;
  the tool and bake names as status bench-only), the seven names of section 5.4, and the chat request fields the front parses beyond
  `SamplerFields` (`ChatReq`, `serve/src/main.rs:1413-1480`: `stop` wire csv-list, `spec`, `hidden`, `logprobs`, `top_logprobs`, `logits_topk`, `checkpoint`, `steer` and `capture` wire json,
  `response_format` wire json-schema, `tools` wire json, `tool_choice`, `neurons`; keys `request.NAME`, group sampling).
  Each new non-request, non-shell key also gets its `[settings.KEY]` table in `docs/settings-template.toml`.
- `lock = "model-shape"` on the build flags `tools/baro` derives from the model file (read `shape_dflags` and `tools/model-id.py`
  for the list), `lock = "launcher"` as in 5.4. `settings-check` accepts the optional fields `lock` and `wire` and refuses other values.
- Readers of `docs/settings.toml` to keep working: `tools/settings-check.mojo`, `tools/operate-audit.mojo`, `face/settings.mojo:55-76`
  (needs key, group, label, type, summary; type one of six), `tools/mcp/baro_mcp.mojo` (reads the file at each call), `tools/profile.mojo`
  (reads the template), the README table.

## 9. Docs and skill (task docs)

- `tools/docs-check.mojo` (new, Mojo, `-I .`):
  `links [--root DIR]` every relative markdown link `[text](path)` in `docs/**/*.md`, `README.md`, `CONTRIBUTING.md`, `skills/**/*.md`
  resolves (anchors cut; links inside code spans and fences skipped; `http:`, `https:`, `mailto:` skipped); prints
  `FAIL links: FILE -> TARGET` per miss, `PASS links: N links in M files`.
  `index [--check]` prints the index skeleton (`- [path](path): first heading`); with `--check` every `docs/**/*.md` except
  `docs/README.md` appears in `docs/README.md` and every path the index lists exists.
  `skill FILE [--repo DIR]` every backticked token of the skill that is a path (`~/...`, or starts with `docs/ tools/ bench/ serve/
  kernels/ face/ profiles/ skills/ cpu/ embed/`) exists; a token under `.work/` is a build output and is skipped.
  One known-good and one known-bad case run before the first verdict (a temp tree with one broken link must fail).
- `docs/README.md`: top-level docs one hand-written line each, grouped (current truth, plans, design, reference, generated); each
  subdirectory a section, one line per file. Generated files are marked "generated, do not edit".
- `docs/archive/`: a doc moves there only when it is superseded or abandoned AND `git grep -n -F PATH` finds no reference outside
  `docs/` (code comments, `docs/settings.toml`, `docs/operate-capabilities.toml`, `CLAUDE.md`, `bench/`, `tools/`, lane-easy's
  `README.md` and `GUIDE.md` via `git grep ... lane-easy --`). A referenced stale doc stays and gets "stale: see X" in the index.
  Moves use `git mv`; `docs/archive/README.md` says where each file came from and what replaced it. The review copies
  `docs/lanes/*.md.codex.md`, `*.md.agy.md`, `*.agy.md` and their twins in `docs/plans/` are the first candidates (17 of the 21 broken links).
- Never moved or edited by task docs: `docs/BASELINE.md`, `docs/settings.toml`, `docs/settings-template.toml`,
  `docs/operate-capabilities.toml`, `docs/OPERATE-AUDIT.md`, `docs/KERNELS.md` (generated), `docs/rules.md`, `docs/design/settings-lane.md`,
  `docs/settings-api.md`, `docs/compute-index.md` (a link into Brain), `README.md`, `GUIDE.md`.
- Skill `~/Brain/Skills/own/mojo-baro/SKILL.md` (canonical; the repo link `.claude/skills/mojo-baro` points at it): fix the dead
  paths of section 1, "P1-P20" -> P1 to P34, the rule count, add rows for the settings tools (`.work/settings-gui`,
  `tools/baro-settings.sh`, `.work/docs-check`) and the docs index; every row of Commands and Route is checked against the tree.
  Commit in the Brain repository by pathspec. `skills/mojo-baro-operate/SKILL.md` and `references/settings.md`: point at the web
  settings page and `docs/settings-api.md`.

## 10. Checks per goal

| goal | check (the way a user meets it) | owner |
|---|---|---|
| 1 summaries and defaults | `.work/settings-check` prints one problem only (README table, D6); `python3 tools/settings-check.py` PASS; count of summaries over 110 = 0; `defaults.tsv` has no open mismatch | data |
| 2a generated, no drift | `.work/settings-gui --check` PASS; a changed summary in a copy -> `FAIL stale`; ci step green | tooling |
| 2b every setting shown | in a browser on the lane's baro-serve: `BaroSettings.selfCheck()` gives rendered = expected = `grep -c '^\[\[setting\]\]' docs/settings.toml` and `missing` empty; search finds `BARO_TMAX`; a request change reaches the request body | gui |
| 2c real apply path | `bench/settings-apply-check.sh` (stub engine): POST with restart, port comes back, `GET /v1/settings` shows `applied` = sent and `env` holds the value; bad value -> 400; a start that fails -> rollback and `last_error`; one real-engine run under gpu-wait: `BARO_TMAX` 16384 -> 32768 read back from `/health` `limits.tmax` | server |
| 3 audit | `.work/operate-audit --check` PASS; `grep -c MISSING docs/OPERATE-AUDIT.md` = 0; section 4 undocumented list (0) | tooling |
| 4 docs | `.work/docs-check links` PASS, `.work/docs-check index --check` PASS, the planted broken link fails | docs |
| 5 skill | `.work/docs-check skill ~/Brain/Skills/own/mojo-baro/SKILL.md` PASS; the Skill tool loads it | docs |
| all | `tools/ci-checks.sh` (only the README line may fail, D6), `bench/preflight.sh` under the 24G scope, `cargo test --release` in `serve/` | integrator |

Claims name their layer (P31): stub engine, no engine (`--audio-only`), or a real model. A real-engine run uses `BARO_TMAX` of at least
16384 and `max_tokens` of at least 16000, goes through `gpu-wait run --timeout S` with `env K=V` inside the queued command, and
measures free VRAM first.

Ports for this lane: server task 18481 and 18482, gui task 18483, integrator 18484. Never 8080, 8081 or 8094.

## 11. Integration order

1. data lands -> tooling regenerates `settings-data.json`, `OPERATE-AUDIT.md`, `capabilities.md` from that commit.
2. server builds against the committed JSON; `cargo build --release --manifest-path serve/Cargo.toml` after every JSON change (the file is embedded).
3. gui verifies on the server binary with `BARO_WEB_DIR=serve/web`, then once more on a fresh build without it (embedded bytes).
4. tooling sets the capability and flag `gui` texts from what gui built; docs runs `index --check` last (new docs: this file, `docs/settings-api.md`, the reports).
5. On the merged tree with lane-easy: `.work/settings-check --readme`, entries for `BARO_HOST` and `BARO_MODELS` get a summary under the rule, regenerate the three generated files.

Proposed changes to files this lane does not own (for the lane report): `README.md` table regenerated (D6); `GUIDE.md` "Configuration"
names the settings page and `tools/baro-settings.sh`; the model picker in `serve/web/app.js:148-246` calls routes baro-serve does not
have (a relaunch with another MODEL through the same supervisor is the natural follow-up, not in this lane).

## Appendix A: seed oracle

The seed JSON was written by a one-off Python script (tomllib -> the format of section 4; `sval` = bool to `true`/`false`, else `str`;
`section` from the template; `path` by the rule of section 4; the `serve_args` list typed in by hand). It is an oracle for field names
and counts (238 settings, 8 presets, 18 flags, 34 capabilities, 7 serve args), not a file to keep: the Mojo generator's output replaces it.
Float text may differ between Python and Mojo; compare numbers, not bytes.
