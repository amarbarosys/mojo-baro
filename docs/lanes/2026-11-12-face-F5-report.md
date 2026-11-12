# Lane F5 report: presets + apply plan (PARTIAL, blocked on F4)

Status: the CPU-testable core is built. UI, Model tab, mount and gates are NOT BUILT: F4's mount and F3's `docs/settings.toml` do not exist (lane-F3, lane-F4 had 0 commits at start). Boss agreed (2026-11-12) to standalone modules against the plan contract.

## Built (commits on lane-F5)
- c941cc5 `face/presets.mojo`, `face/apply.mojo`, `face/presets_test.mojo`, `face/testdata/settings-sample.toml`
- a91127b `startup_staged`: Balanced is staged at face start (owner decision)
- Vendored `toml/` package reads settings and presets (no own reader); build with `-I . -I face`.
- presets.mojo: `presets_from_text`/`load_presets` ([[preset]], value order kept), `apply_preset` (staged Dict, returns changed count), user presets `save_user_preset`/`delete_user_preset` in `~/.config/mojo-baro/presets.toml` (override `MOJO_BARO_PRESETS`; replace by name; dotted keys and quotes round trip).
- apply.mojo: `restart_keys` (from `[[setting]] restart = true`), `plan` (restart list / live list), `ApplyPlan.text` (the plain text for the Apply dialog), `with_fit`/`run_fit` (shells `pack-fit PACK --tmax N`, parses FITS/TIGHT/NO), `blocked()` when NO, `restart_cmd` (env of staged BARO_* + `tools/baro serve MODEL --port N`).

## Gate
- `face/presets_test.mojo`: PASS (fixture, apply, startup default, user round trip incl. replace/delete, plan text, verdict, commands). Build: `./.venv/bin/mojo build -I . -I face face/presets_test.mojo -o .work/presets_test`.
- Full CPU suite: `JOBS=2 bench/preflight.sh > .work/F5-gate.txt`, exit 0, `PASS preflight b7c627152a3b` (evidence `.work/F5-gate.txt`, `.work/preflight/`). First run exited 1: 4 cargo tests, missing `.work/ailab` symlink in the worktree; linked to main's, rerun passed. No test edited.
- Test count before/after: UNVERIFIED as a number. preflight does not list face tests; presets_test is one new standalone test (not wired into preflight/run-tests). Item floor not stated in the plan.
- GPU `run-tests.sh` and the restart read-back: NOT RUN (owner: shared small jobs only).

## NOT RUN / remaining (cold session)
1. After F3 and F4 merge: rebase on main; test against the real `docs/settings.toml`; confirm Balanced/Fast/Quality names exist in it.
2. `face/presets_ui.mojo` (not written): preset list per group on the Presets tab, save/delete buttons, Apply button with confirm showing `ApplyPlan.text`, disabled when `blocked()`; mount from F4's tab bar. Needs F4's widgets.
3. Apply: stop engine, run `restart_cmd`, wait for `/health`, show the fail word from dash.mojo. Not written.
4. Model tab (GGUF picker, pack lookup via `tools/baro`, model card from dash.mojo): not written.
5. Offscreen frame + OCR gate for the Presets/Apply plan text. No PNG produced; none opened (owner asleep: no images or windows). PNG paths: none.
6. GPU later: `gpu-wait run --shared --vram 1`, restart with changed `BARO_TMAX`, read back from the engine log.
7. Wire presets_test into a run-tests or ci step.

## Findings
- Mojo `Dict[]` indexing raises: plan/text/restart_cmd are `raises`.
- A string setting holding "true" or "123" reads back as bool/int after a user-preset round trip (documented in presets.mojo).
- `pack-fit` has no `--used-gb` flag in its usage line (the skill table lists one); only `--tmax` is passed.
- QUESTION for the imkit owner: tabs, slider, dropdown, text field widgets are not in imkit; F4 builds them in `face/`, F5 UI will reuse them.
- Skills: mojo-baro read; mojo-dev and lanes not loaded.
