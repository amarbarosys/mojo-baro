# Lane settings, task data: settings truth

Branch `lane-settings`. Files: `docs/settings.toml`, `docs/settings-template.toml`, `tools/settings-check.mojo`, `tools/settings-check.py`,
`docs/lanes/2026-12-02-settings/defaults.tsv`. Skills used: mojo-baro, mojo-dev, writing-hub, dev-practice-hub.

## Counts

| | before (d6cce6d) | after |
|---|---|---|
| `[[setting]]` | 238 | 296 |
| `[[preset]]` | 8 | 8 |
| groups engine / model / front / sampling / tools | 164 / 33 / 22 / 17 / 2 | 167 / 33 / 54 / 30 / 12 |
| kinds env / build / server-env / request / shell / external | 151 / 44 / 25 / 14 / 3 / 1 | 153 / 45 / 52 / 27 / 18 / 1 |
| status stable / experimental / bench-only | 152 / 54 / 32 | 190 / 63 / 43 |
| `lock` model-shape / launcher | none | 18 / 6 |
| `wire` set | none | 13 request keys (8 scalar, 3 json, 1 csv-list, 1 json-schema; the 14 older request keys default to scalar) |
| names the gate sees in the code | 223 | 273 (wide scan) |
| summaries that fail the rule (over 110 characters, backtick, ellipsis, date, path, hash) | 87 settings, 3 presets | 0 |
| longest summary | 205 characters | 110 |
| defaults compared with the code | 0 | 269 rows in `defaults.tsv` (252 match, 8 explained, 9 fixed) |

## Gate changes (`tools/settings-check.mojo`, `.py`)

- Scan: the audit's wide scan (`tools/operate-audit.mojo scan_reads`). Old scan 223 names, new scan 261 on the first tree; the
  difference was exactly the 38 names of `docs/OPERATE-AUDIT.md` section 4 and nothing else (read by hand with `comm`). Kind rule: the
  old rule first (getenv env, get_defined build, `env::var` server-env), then for names the old scan did not see: a quoted name after a
  call parenthesis in `serve/src/**/*.rs` is server-env, in a `.mojo` is env, only `-D` is build, only shell scripts is shell.
  The Python gate skips shell names for the template check (the template has none, as before).
- New optional fields: `lock` (`""`, `model-shape`, `launcher`; refused on request keys) and `wire` (`scalar`, `csv-list`, `json`,
  `json-schema`; refused on other kinds). Each refusal was tried with a planted file.
- Summary rule for settings and presets, each rule tried with a planted summary: more than 110 characters (counted in code points),
  backtick, `...` or the ellipsis character, an ISO date, a file path (a word with a known folder prefix, or ending in .mojo .rs .sh
  .toml .md .py .json .tsv .gguf), a commit hash, the words receipt and ledger. Glossing terms of art is not machine-checkable: done by hand.
- The two ci falsifiers still fail as planted (`BARO_TMAX` deleted: `missing from docs/settings.toml: BARO_TMAX`; `BARO_POOL` renamed
  to `BARO_ZZ_NOT_IN_CODE`: `not read by the code`).

## New keys (58)

- Audio, group front, server-env, from `serve/src/audio.rs`: `BARO_WHISPER_BIN`, `BARO_WHISPER_MODEL`, `BARO_WHISPER_LANGUAGE`,
  `BARO_WHISPER_BEAM`, `BARO_WHISPER_THREADS`, `BARO_WHISPER_PORT`, `BARO_WHISPER_IDLE_SECS`, `BARO_WHISPER_NO_GPU`, `BARO_GPU_WAIT`,
  `BARO_TTS_BIN`, `BARO_TTS_VOICE`, `BARO_TTS_OUT_DIR`, `BARO_TTS_TIMEOUT_SECS`.
- Router (status experimental), `serve/src/bin/router.rs`: `BARO_ROUTER_MDNS_HOST`, `BARO_ROUTER_ENGINES`, `BARO_ROUTER_ADMIN_TOKEN`,
  `BARO_ROUTER_NODE_ID`, `BARO_ROUTER_ADVERTISE_IP`.
- Vision, `serve/src/vision.rs`: `BARO_MTMD_EMBED`, `BARO_MMPROJ`, `BARO_TEXT_GGUF`, `BARO_IMAGE_MAX_TOKENS`, `BARO_VISION_DIR`.
- Engine and tools: `BARO_THREADS` (CPU engine), `BARO_TOOL_ARGS` (lock launcher), `BARO_KVG` (bench-only, see open points).
- Scripts (kind shell, mostly bench-only): `BARO_ANTHROPIC_PILOT_ADMITTED`, `BARO_ANTHROPIC_SERVE_ADMITTED` (lock launcher),
  `BARO_BUILD_FLAGS`, `BARO_CHAT_TEMPLATE_FILE`, `BARO_DEVICES`, `BARO_EMBED_DIR`, `BARO_MTP_STATS`, `BARO_MULTI_WORK`,
  `BARO_PACK_TOOL`, `BARO_REBAKE_REF`, `BARO_RUN_ENV`, `BARO_TUNE_TABLE`.
- The seven of design 5.4: `BARO_SETTINGS_FILE`, `BARO_SETTINGS_WRITE`, `BARO_RELAUNCH` (lock launcher), `BARO_WEB_DIR` (experimental),
  `BARO_EXTRA_DFLAGS` (lock launcher), `BARO_SERVE_ARGS_JSON` (lock launcher), `BARO_APPLY_TIMEOUT_S`. Verified against the lane tree:
  `serve/src/settings.rs` (commits 8874151 and 3e5b8f3) and `tools/baro-settings.sh` exist and read all seven, so no "not read by the
  code" line remains for them.
- Request fields (kind request, group sampling): `request.stop` (csv-list), `request.spec`, `request.hidden`, `request.logprobs`,
  `request.top_logprobs` (0 to 20), `request.logits_topk` (0 to 20), `request.checkpoint`, `request.response_format` (json-schema),
  `request.tools` (json), `request.tool_choice` (enum auto none required), `request.neurons`, `request.steer` (json),
  `request.capture` (json). Each summary was written after reading `ChatReq`, `compute_stop`, `spec_default`, `check_response_format`,
  `resolve_tool_choice`, `steer_capture` and `latent_sample` in `serve/src/main.rs`.

Non-request, non-shell new keys (30) also have a `[settings.KEY]` table in `docs/settings-template.toml`; the template now lists 251 keys.
`lock = "model-shape"` is on `BARO_MODEL` and the 17 shape flags `tools/model-id.py` emits for `tools/baro` `shape_dflags`
(`BARO_H`, `N_LAYERS`, `ATT_EVERY`, `NQH`, `NKVH`, `HD`, `NROT`, `N_EXP`, `TOPK`, `E_FFN`, `SH_FFN`, `SSM_NH_K`, `SSM_NH_V`,
`SSM_STATE`, `VOCAB`, `FFN`, `YARN`).

## Defaults (`defaults.tsv`)

Candidates found by a script (regexes for `getenv("K", D)`, `get_defined_*["K", D]`, `${K:-D}`; `env::var` sites by hand), every non-match
read by hand. Fixed in the TOML and the template: `BARO_TMAX` 16384 to 32768 (baro-serve sets 32768; the engine alone sizes it from free
VRAM; the old "engine default 1088" text was stale), `BARO_STATE_INT8` true to false (the engine reads default 0), `BARO_PACK`
`.work/moe-w1/pack` to `.work/engine-pack-q4`, `BARO_CTX_MAX`, `BARO_TMAX_HEADROOM_GB`, `BARO_TEST_FAILWORD` gain defaults,
`BARO_H`, `BARO_N_LAYERS`, `BARO_NKVH` lose a default that differs by family (and now list both families), template defaults of
`BARO_MEGA` and `BARO_ATT_SPLIT_T` follow the table. No row is open.

## Open points for the owner or other tasks

1. `BARO_STATE_INT8` disagrees between the engine (`serve/engine.mojo:188`, default 0, writes f32) and baro-serve (`serve/src/state.rs:399`,
   unset means int8). The table follows the engine; the help says so. One of the two should change (not this lane's files).
2. The gate and the audit report five names the lane tree reads but no entry covers: four are fake keys in test fixtures of
   `serve/src/settings.rs` (`BARO_NOPE`, `BARO_WARM_FILE`, `BARO_FLAGS`, `BARO_TEMP`), one is `BARO_HOST` read by `tools/baro-settings.sh`
   (lane-easy adds that entry; copying it here would duplicate the key at the merge). Fix for the four: use real keys in the tests
   (`BARO_TMAX`, `BARO_SPEC`, `BARO_KVQ`, `BARO_PACK`) and build the unknown name with `format!`, so the scan does not see a read.
3. `BARO_KVG` is named only in the usage text of `tools/state_diff.mojo`; the engine has no `get_defined` read of it (checked).
   It has an entry (bench-only) because the scan finds the name. Better: reword that usage text and drop the entry.
4. `face/settings.mojo` sends only `sampling.*` keys in the chat body: the 13 new `request.*` rows show in the face but are not sent
   (the web page sends them through `wire`, task gui).
5. Not in the table: `checkpoint_id` and `max_completion_tokens` (also parsed by `ChatReq`), `BARO_PACK` and `BARO_SERVE` are
   chosen by the launcher but not locked (the brief named only the 5.4 names).

## README

`.work/settings-check` reports `README.md settings table is stale`: expected (D6). On the merged tree run `.work/settings-check --readme`:
the 13 basic non-request rows get the new plain summaries and `BARO_TMAX` shows default `32768`; no row is added or removed.

## Readers rebuilt and run after the edits

`face/settings.mojo` through `.work/settings_test` (PASS, every group on a tab), `tools/profile.mojo` `check` (7 profiles, 0 problems),
`tools/mcp/baro_mcp.mojo` (`explain_setting` of a new key, `preset` Fast answer), `tools/operate-audit.mojo` on a scratch copy
(5 undocumented names, the five of point 2, 0 MISSING), the two ci falsifiers.
