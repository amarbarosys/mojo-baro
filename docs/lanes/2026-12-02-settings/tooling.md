# Lane settings, task tooling: report

Task: one Mojo generator for the GUI settings data, an audit whose "in GUI?" column is read from that data, ci wiring, the face tools group.
Branch `lane-settings`, 2026-12-02. Skills loaded: mojo-baro, mojo-dev, bench-gates, dev-practice-hub (plus model-bringup, linked because the
write gate matched it). Generated files were rebuilt from `docs/settings.toml` at commit `1f859af` (the data task's commit), in the order
`.work/settings-gui`, then `.work/operate-audit`; `docs/settings.toml` was clean in the tree when I ran them.

## What landed

| piece | commit | files |
|---|---|---|
| generator, JSON replaces the Python seed, `[[serve_arg]]` tables, D3 `gui` fields | 4990db6 | `tools/settings-gui.mojo`, `serve/web/settings-data.json`, `docs/operate-capabilities.toml` |
| face group tools on the Front tab, test that every group has a tab | 03f7998 | `face/settings.mojo`, `face/settings_test.mojo` |
| audit reads the GUI data, fails on MISSING and undocumented names, three more planted defects | 89693a8 | `tools/operate-audit.mojo`, `tools/operate-audit-check.sh` |
| five ci steps | 73ad002 | `tools/ci-checks.sh` |
| regenerated data and audit from `1f859af`, request keys linked to capabilities | 0f27150 | the three generated files, `docs/operate-capabilities.toml`, `tools/operate-audit-check.sh` |

## Generator

Build: `./.venv/bin/mojo build tools/settings-gui.mojo -I . -o .work/settings-gui`. Usage and output words are those of design section 4:
no flag writes the file and prints `wrote serve/web/settings-data.json (N settings, P presets, F flags, C capabilities)`; `--check` prints
`PASS settings-gui: N settings` or `FAIL stale: ...`; `--root DIR` renders another tree. A group that no tab lists is `FAIL tabs: group X has no tab (KEY)`.
Strings go through the vendored `json/` serializer (`Json.of(s).dumps()`, ASCII only); the layout (key order, one array item per line) is built here.

Checks run by hand before the first use:

- Seed comparison (before the seed was replaced): `jq -S` of the generator output and of the seed, with `generated_by` and `serve_args` cut, were
  byte-identical (238 settings, 8 presets, 18 flags, 34 capabilities); the key order of every setting entry equals the design; `serve_args` equal to the
  seed's seven entries. Mojo and Python print floats the same way for this file, so even the float text agreed.
- Known-bad cases: a scratch copy with one summary changed prints `FAIL stale` (exit 1); a copy with one setting moved to group `zzz` prints
  `FAIL tabs: group zzz has no tab (BARO_EMU_GFX12_ROWS)` (exit 1); the unchanged copy prints PASS.
- Reader of the JSON file: `baro-serve` embeds it (server task, `cargo build` after each regeneration), the web page fetches it (sw.js serves it
  network first), the supervisor reads it. The generator does not touch `sw.js`.

`docs/operate-capabilities.toml` gets seven `[[serve_arg]]` tables read from `parse_opts` (`serve/src/main.rs`): `--parallel`, `--max-inflight`,
`--warm`, `--warm-tools`, `--warm-save`, `--tokenizer`, `--chat-template-file`. The reader `tools/mcp/baro_mcp.mojo` was built once
(`mojo build tools/mcp/baro_mcp.mojo -I . -I face -I tools/mcp -o .work/baro-mcp`) and its `capabilities` tool, called over stdio with `id = spec`,
returned the new text.

## Audit

`gui_of` is gone. A setting row looks its key up in `serve/web/settings-data.json` and reads `yes (control): web <tab> tab[, advanced]; face <tab> tab`;
a setting with a `lock` reads `yes (shown, read-only: taken from the model file | chosen by the launcher): ...`. (The brief spelled the string
`yes: web ...`; I used the D3 words so the column stays honest and the counts below can be read from the file. Both start with `yes`.) The face part is
`face_tab` in the audit, a mirror of `tab_lists` in `face/settings.mojo`; group tools maps to Front.

`--check` fails on: any `MISSING` cell (printed as `FAIL gui: setting KEY is not in serve/web/settings-data.json (MISSING)`), a capability or flag `gui`
that is not `yes (control): <Tab> tab ...` or `yes (shown, read-only: REASON): <Tab> tab ...` with `<Tab>` a title of `tabs[]` in the JSON, and a
non-empty "read by the code, not in docs/settings.toml" list (`FAIL undocumented: N names ...`). Only the first tab named is checked against the titles.

Counts, from section 4 of `docs/OPERATE-AUDIT.md` (a table the audit now writes itself):

| table | yes (control) | yes (shown, read-only) | rows |
|---|---|---|---|
| settings | 272 | 24 | 296 |
| capabilities | 24 | 10 | 34 |
| flags | 7 | 11 | 18 |

`grep -c MISSING docs/OPERATE-AUDIT.md` prints 0. The 24 read-only settings are the 18 `model-shape` and 6 `launcher` locks of the data task.
The capability and flag texts were checked against `serve/web/settings.js` (tabs from `tabs[]` plus This device, Launch tab = serve arguments as controls plus
program flags for reference, Capabilities tab = one card per capability, apply read-back `tmax kv spec_k seqs`) and agree.
Two honest limits stated in the texts: BARO_KVQ and BARO_SHARED_EXP are build settings that the face stages but cannot apply (its restart passes environment only,
ledger 2026-11-14), so the web page is the control for them.

`tools/operate-audit-check.sh` plants nine defects in copies, each must fail: unknown setting in a capability, unknown status word, flag naming a missing
setting, stale audit file, stale skill reference, citation of an untracked file, a capability `gui` naming no tab (new), a setting removed from a copy of the
JSON (new), a name the code reads that the docs lack (new; the planted name is built from a variable because the scan reads the script too).

## Face

`face/settings.mojo`: `tab_lists(i, group)`; group tools is listed on the Front tab. `face/settings_test.mojo` asserts that every group of the real
`docs/settings.toml` has a tab and that BARO_MCP_URL is shown on Front with Advanced on. Known-bad: with the tools clause removed the test exits 1 with
`group tools (BARO_MCP_URL) has no face tab`. `face/settings_gate.sh` needed no new labels. The Front+Advanced frame was rendered with a scratch copy of
`face/settings_gate.mojo` (real settings, scrolled to the tools rows), downscaled to 768 px and looked at: the Front tab, Advanced on, shows BARO_MCP_URL with
its summary and BARO_MCP_REPO below it.

## ci steps added (after the operate-audit step), output lines from one `tools/ci-checks.sh` run

| step | output | state |
|---|---|---|
| operate-audit-check (nine defects) | `FAIL undocumented: 5 names the code reads are not in docs/settings.toml, first BARO_FLAGS` | red, waits on the 5 names below |
| settings-gui drift and falsifier | `PASS settings-gui: 296 settings`, `falsifier: a changed summary fails with FAIL stale` | OK |
| no hard-coded keys in settings.js, index.html, app.js | `keys come from serve/web/settings-data.json only` | OK |
| web.rs asset table and sw.js SHELL | `web.rs lists the 3 files, sw.js SHELL names settings.js and settings.css` | OK |
| baro-settings.sh syntax and show | `show: no saved settings (.work/ci-no-such-settings.json does not exist)` | OK |
| docs-check links, index, skills | operate skill `PASS skill: 15 paths`; mojo-baro skill `PASS skill: 55 paths`; `links` and `index --check` fail on `docs/README.md -> lanes/2026-12-02-settings/tooling.md` (this file, now written) and `gui.md` (task gui) | red until both reports exist |

The same run also reports `settings-check` (template and `.work/settings-check`) red on the same five names, and the expected README table line (design D6).
Five checks failed in total: the two settings-check steps, the audit step, and the two docs-check steps that name the missing reports.

The nine planted defects were also run for real against a scratch tree that holds the real tracked `serve/`, the real `docs/` files and five stub
settings for the five names (`.work/oac-base`, not committed): all nine printed `ok falsifier`, and the script ended `PASS operate-audit-check`.
That proves the green path and every defect; it does not replace the run on the real tree, which waits on the five names.

## Needs from other tasks

- Task server: `serve/src/settings.rs:530-542` holds four test strings the audit scan reads as names the code reads (`BARO_NOPE`, `BARO_WARM_FILE`,
  `BARO_FLAGS`, `BARO_TEMP`). Build them without a `("BARO_X` literal (for example `format!("BARO_{}", "NOPE")`) or give them real entries in
  `docs/settings.toml` and the template (task data). The same four block `tools/settings-check.py` and `.work/settings-check`.
- Integrator, merge step 5 of the design: `BARO_HOST` (read by `tools/baro-settings.sh:120`) gets its entry with lane-easy's `BARO_HOST` and `BARO_MODELS`;
  then regenerate `.work/settings-gui`, `.work/operate-audit` and run `.work/settings-check --readme`.
- Task gui (or integrator): the face gate has no Front+Advanced frame; add one to `face/settings_gate.mojo` (not mine) that loads the real
  `docs/settings.toml` and expects `BARO_MCP_URL`. `BARO_STATE_HMAC_KEY` and `BARO_ROUTER_ADMIN_TOKEN` are secrets shown as plain text inputs in both GUIs.
- After the five names are resolved: run `tools/operate-audit-check.sh` once on the real tree, regenerate the three generated files, run `tools/ci-checks.sh`.
