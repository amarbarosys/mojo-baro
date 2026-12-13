# xfuse t2 (X1): Fuse panel in serve/web, report

Lane `lane-xfuse`, builder t2-gui. Spec: `docs/design/xfuse.md` (sections 2.2, 3.3 to 3.6, 9). Skills loaded: mojo-baro, latent,
design-hub, dev-practice-hub, lanes (plus corewait and bench-gates, linked by the work gate).

## What shipped

Files (all inside the owned set, no new shipped asset, `serve/src/web.rs` untouched):

| file | change |
|---|---|
| `serve/web/index.html` | header `Fuse` button, `#fuse-backdrop` sheet (presets, engines, editor) |
| `serve/web/app.js` | Fuse module, fuse chat path, member blocks, metadata line |
| `serve/web/app.css` | panel, pills, member blocks, phone layout (header wraps at 520 px) |
| `serve/web/sw.js` | `CACHE` = `baro-shell-v4` |
| `serve/web/test/mock-fuse.mjs` | dev mock of the spec routes and SSE (not shipped), also a `--proxy` mode for a real server |

Behaviour:

- Fuse opens a modal sheet (focus trap, Escape, focus returns to the button). It loads `GET /v1/fuse/members` and `/presets`.
  Any 404 shows "Fusion is off on this server" and the line `baro-serve --fuse-dir profiles/fuse`; the chat is then unchanged.
- Editor: add a member (unavailable members disabled with the reason), remove, speaker (not also a member), channel text, latent
  or both, weight (order, 0 skips; title and visible hint), resident, optional system text, hidden layer and bridge only for
  latent or both, name checked against `[a-z0-9][a-z0-9-]{0,31}` before the request, description. Save is `PUT /v1/fuse/presets/{name}`
  with the spec 2.2 keys and no `measured`. Server 400 and 409 messages go next to the field they name.
- Preset list: members, channel, source, badge. `measured` shows the verdict word and the per-arm counts; `unmeasured` otherwise.
  Shipped presets are read-only (View, Duplicate). User presets: Edit, Duplicate, two-step Delete. Use selects the preset and stores
  `{"use": name}` under `localStorage` key `baro.fuse.v1`; existing keys are untouched.
- Load and Unload call `POST /v1/fuse/load` and `/unload`; `GET /v1/fuse/status` is shown as a table (member, role, state, tmax,
  kv, vram MB, gtt MB) plus card used and total VRAM, polled every 3 s while the sheet is open. Load errors show code, message and
  the extra fields of the error body.
- Chat with a fuse model: body is `{model:"fuse:<name>", messages, stream, temperature, max_tokens, top_p, top_k, min_p, seed?, stop?}`
  only. Chunks with empty `choices` and `fuse.member` fill one closed `<details>` per member (title is name and phase, think and
  answer text stream in). Speaker chunks render as before, including `reasoning_content`. The final chunk adds one metadata line:
  preset, arm, badge, per engine tmax, kv, vram_mb, and bridge file name plus soft rows for latent arms. Stop still aborts and posts
  `/v1/cancel`.
- A plain server or a non-fuse model sends the same body as before (checked: no `model` key, same field list).

## Checks and what each proves

All screenshots are under `.work/xfuse/t2/` (gitignored, 760 px or 390 px wide, each opened and judged).

| check | target | result |
|---|---|---|
| Done check (below) | mock = stub | PASS |
| PUT body matches spec 2.2, no `measured` key, no PUT for empty or invalid names | mock = stub | PASS |
| Server 409 for a shipped name shows at the name field | mock and REAL server | PASS |
| Disabled speaker (`soft_pad_id` -1) disables latent and both with a visible reason | mock and real member data | PASS |
| Unavailable member disabled with reason in speaker and add lists | real server (forge1-e2b) | PASS |
| `fuse_disabled` 404 panel with the start line; stale stored `use` sends no `model` | mock `--disabled` | PASS |
| Stop sends `/v1/cancel` with the chat id, composer resets | mock = stub | PASS |
| Delete clears `use`; Duplicate gives a free name; Use toggles `aria-pressed` | mock = stub | PASS |
| Every input, select, textarea and button has an accessible name (26 of 26); targets at least 36 px, 44 px on phone | live DOM | PASS |
| Contrast (computed): body, muted, pills, buttons 5.4 to 15.5; control border 3.55 | live DOM | PASS |
| Phone width 390 px: header wraps, sheet scrolls, no horizontal scroll | mock = stub | PASS |
| Save, list, 409 and status against the built `baro-serve --fuse-only --fuse-dir profiles/fuse` through `--proxy` | REAL server | PASS |
| Load and chat on a real fuse model | real server | UNVERIFIED, see below |

Real server (`serve/target/release/baro-serve`, `--help` lists `--fuse-dir` and `--fuse-only`) was started with a user dir under
`.work/xfuse/t2/userdir`. Findings from it, all fixed in the panel:

1. Error shape: `error.type` is the machine word (`fuse_invalid`, `fuse_preset_readonly`, ...) and `error.code` is the HTTP number;
   spec 3.3 puts the word in `code`. The panel reads either. The server also sends `error.key` (`name`, `speaker`,
   `member[0].id`, `measured`), which the panel uses to pick the field.
2. A fuse chat with any field outside the 12 the server reads is refused with 400 (`spec`, `frequency_penalty`, ...). The existing
   chat body carries those, so the fuse path builds its own body (list above). The thinking toggle cannot be sent to a fuse model.
3. The server saves a latent preset with no bridge (200); the 409 comes at load. The panel is stricter: latent and both are
   disabled with a visible reason while a member with weight above 0 has no bridge, and Save is off in that state. A "Set bridge
   files" button reveals the bridge fields in text mode so a path can be typed. See needs.
4. Real GET shapes (`hidden_layer: null`, no `env` in members) match the mock after the shape fix in the mock.

Load and chat on a real fuse model were not run: the card showed 16.6 to 23.9 GB used by other lanes during the check, a load
would start engines outside `gpu-wait`, and the brief said no GPU. UNVERIFIED: the SSE chunk shapes against the real coordinator
(the mock copies spec 3.5 field for field), the load error rendering against a real 503 body (checked only with the mock's 404 and
a network path), and the member block with real think text.

## Done check (the way a user meets it)

`node serve/web/test/mock-fuse.mjs 8796` (stub) and the browser at `http://127.0.0.1:8796/`, a fresh origin that first held the
OLD shell (cache `baro-shell-v3`, seeded from `git show HEAD:serve/web/*` served with `--web`):

1. Mock restarted on the new files; reload 1: cache keys `["baro-shell-v4"]` (v3 deleted on activate), page still the old shell;
   reload 2: new shell, Fuse button present.
2. Fuse, New, add Llama 3.1 8B Instruct (speaker Ornith 1.5 9B, channel text), name `t2-final`, Save. Mock log:
   `PUT /v1/fuse/presets/t2-final {"name":"t2-final","description":"","speaker":"ornith15-9b","channel":"text","share":"all","max_member_tokens":16000,"max_soft_rows":2048,"prefix_wrap":"bare","members":[{"id":"llama31-8b","weight":1,"resident":true}]}`.
3. List: `qwen-llama | shipped | text | measured | below_text` with `verdict below_text | n 200 | alone 121 | text 139 | latent 118 |
   shuffled 117 | no-content 119 | random 116`; `t2-final | user | text | unmeasured`. Use on t2-final, `baro.fuse.v1` = `{"use":"t2-final"}`.
4. Chat: member block "Llama 3.1 8B Instruct done" (closed, think text 122 chars grew from 115 during the stream), speaker answer
   "The answer is 55 ...", metadata `fuse:t2-final | arm text | unmeasured | llama31-8b tmax 16384 kv int8 vram 7210 MB |
   ornith15-9b (speaker) tmax 16384 kv int8 vram 9120 MB`. Screenshot `10-final-check-chat.png`.

Passed against the mock (stub). Real server: save, list, 409 and status PASSED through the proxy; load and chat UNVERIFIED (above).

## Service worker and readers of the state

- `CACHE` is `baro-shell-v4`. A returning browser needs two loads to see the new shell: the first load is served cache-first from
  the old cache while the new worker installs and deletes v3; the second load is the new shell. This is the existing cache-first
  design, not changed here.
- Dev trap: while editing the shell without a new `CACHE` name, a browser keeps the old file. Unregister the worker and clear
  caches between edits (done in the checks).
- Collision across lanes (read from the worktrees): `lane-settings` also sets `baro-shell-v4` for a different shell, and
  `lane-features` uses `baro-shell-v5-feat`. See needs.
- Readers of `/v1/models`, `/health`, chat routes: untouched (no `serve/src` edit). The panel adds GETs to `/v1/fuse/*` only when
  the Fuse button is pressed, or at load when a `use` is stored (two 404s on a plain server).

## Needs

1. Integration (merge of `lane-xfuse`, `lane-settings`, `lane-features` all edit `serve/web/*` and `sw.js`): pick ONE new `CACHE`
   name newer than all three (for example `baro-shell-v6`) in the merged `sw.js`; `baro-shell-v4` is used by two different shells
   and `baro-shell-v5-feat` by a third, so a browser that visited one lane would keep a stale shell. The merge of `index.html`,
   `app.js` and `app.css` needs a hand merge in the three files.
2. t1 (`serve/src/fuse.rs`): spec 3.3 says the machine word is `error.code`; the built server puts it in `error.type` and the HTTP
   number in `error.code`. Either update the spec text or the server. The panel accepts both.
3. Decision for Mario: the panel blocks Save for latent or both while a member has no bridge, the server does not. Say if a
   draft latent preset without a bridge should be saveable (then the Save block becomes a warning only).
4. Adjacent bug, not changed (behaviour of the plain chat must stay as before): `sendMessage` pushes the user message into
   `conversation` and `buildMessages` appends it again, so every request carries the last user turn twice (visible in the mock log).
   A one-line fix in `buildMessages` is available on request.
5. Lesson for integration (`docs/rules.md` is not mine): a fuse request body is strict, so a client must build it from the 12 allowed
   fields; and a shell edit needs a new `CACHE` name or the worker serves the old file.
6. Follow-up check once GPU is free: load `qwen-llama` from the panel under `gpu-wait`, chat once, compare the live SSE with
   the mock shapes, then fill this report's UNVERIFIED rows.
