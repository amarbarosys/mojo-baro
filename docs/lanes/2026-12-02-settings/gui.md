# Lane settings, task gui: the web settings page

Owner files: `serve/web/settings.js`, `serve/web/settings.css`, `serve/web/index.html`, `serve/web/app.js`, `serve/web/sw.js`.
Contract: `docs/design/settings-lane.md` section 6. Check record: `docs/receipts/settings-lane/gui-check.txt` (stub engine layer, browser).
Commits: 82a24cb (page), 1381802, 52b7b56, 69c9bfa, 0380f8e (fixes found while checking), 60eec56 (separate bug fix in app.js).

## What the page shows

Everything comes from `serve/web/settings-data.json`; no setting key is written in the three files the ci greps. The panel opens from the gear
button, in the same `#settings-backdrop` / `.sheet` container as before, with `div#settings-root` inside.

| tab | content | count | control or read-only |
|---|---|---|---|
| Chat request | presets strip, then every `sampling` group row (request fields) | 30 | control, live per chat, stored in the browser |
| Engine | rows of group `engine`, section chips (build, serving, memory, speed, ...) | 167 | control when the server allows writes and the row is not locked, else read-only |
| Model | rows of group `model` | 33 | same |
| Server | rows of group `front` | 54 | same |
| Tools | rows of group `tools` | 12 | same |
| Launch | the 7 `serve_args` as controls (saved under `args`), then the 18 program flags as text rows | 25 | args control; flags read-only text, three of them link to a setting |
| Capabilities | the 34 capability cards (status word, how to turn on, default, best standard, check, source, GUI text) | 34 | read-only text; 24 cards link to the settings they use |
| This device | server address, system prompt, clear conversation | 3 | control, browser state only (not in the settings list) |

Counts from `BaroSettings.selfCheck()` on the embedded build: settings rendered 296, expected 296, `grep -c '^\[\[setting\]\]' docs/settings.toml` 296,
missing empty; serve_args 7/7; flags 18/18; capabilities 34/34; page hash = server `data_hash` = 83e4914222d5973c.

Kinds in the data today (296 rows): request 27, env 153, server-env 52, build 45, shell 18, external 1. Locked rows: 18 `model-shape`, 6 `launcher`
(shown with the reason, control disabled). Wires: scalar 22, csv-list 1, json 3, json-schema 1. For the audit text (task tooling): a row is
"yes (control)" when its kind is not locked and the server route works; "yes (shown, read-only: REASON)" for the 24 locked rows and for every
engine, server, build and shell row on a server that has no `/v1/settings`, no write permission (non-loopback bind) or no restart.

Row layout: label, key in mono, the summary as visible text, the control for the type (switch, number with min and max, select for enum, text for
string, path and csv-list, textarea for json and json-schema), badges (stable, experimental, bench-only, restart needed, locked with its reason,
changed not saved, saved not applied), a meta line (default, running value from `env`, saved value, reset), and a Details toggle with `help`, models,
section, kind, level, status, range and choices. Search covers key, name, summary and help over all tabs and ignores the advanced toggle; the count line
says how many match. Show advanced is stored per browser. Status chips filter a tab; section chips appear on any tab with two or more sections.

Apply flow: a sticky bar "N changes, M need a restart" with Apply and restart, Save only, Discard. One POST, then a `/health` poll each second
(refused, then the 503 phase word, then 200 and a read of `GET /v1/settings`). Success is shown only when the server's `applied` block holds what was
sent; the line below it is the server's own `engine` read-back (tmax, kv, spec_k, seqs). A new `last_error` gives the red "Apply failed, rolled back"
banner with the text. 409 `engine_busy` offers "Restart anyway". A server with no `/v1/settings` leaves request fields working and the rest read-only.

Request body: stored as `baro.settings.v4` `{request, device, ui}`; v3 is migrated once and left in place. `requestBody()` builds the object through
each entry's `path` and `wire`; a field is sent only when set, except temperature 0.7 and max_tokens 16000. Invalid JSON blocks the send and opens the
panel on the field with the message.

## Differences to review

1. The old client always sent top_k 0, min_p 0, both penalties 0, `spec:false`, `hidden:false` and `enable_thinking:true`. The new page omits unset fields
   (design 6). `spec:false` was an explicit "no speculation"; an omitted `spec` now follows the server default.
2. Bug fix in its own commit: every request carried the last user message twice (`buildMessages` added the text that `sendMessage` had already pushed).
3. app.js diff is small: the fifteen fields, three element lookups and the open/close code are gone; it listens to two events from settings.js
   (`baro:settings-closed`, `baro:clear-conversation`) and calls `BaroSettings.device()`, `requestBody()`, `firstInvalid()`, `open()`, `close()`.
   The model picker code is untouched.

## Not verified

Real-engine apply (the server task's `--real` run); 409 engine_busy against a busy engine; restart mode none and write-disabled servers in the browser;
button activation by Enter or Space (the devtools type tool cannot send the character); a real phone; Lighthouse; a screen reader.

## Open taste questions for the owner (D7: the page keeps the app.css tokens)

- The primary button and the pressed chip use `--bubble-user` (white text 5.51:1) instead of `--accent` (white on accent is 3.6:1). Keep, or change the
  token for the whole app?
- Status badges use the three signal colours with a 1 px outline. House dark style (tokens.css, glow cards) was not applied.
- The sheet is a bottom sheet at 380 px and a 880 px wide centred panel above 640 px; 296 rows are one long scroll per tab (search is the shortcut).
  A two-pane layout (groups left) is possible on desktop.
- The advanced toggle hides 277 of 296 rows by default. Basic-only first view or everything visible?
- "Reset to default" removes the saved key (a staged removal); it does not write the default value.
