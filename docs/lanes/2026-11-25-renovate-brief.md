# Lane renovate: hardcore polish of mojo-baro (bugs, debloat, dead code, optimise)

Worktree `~/Projects/mojo/mojo-baro-lanes/renovate`, branch `lane-renovate` (from main cf1af3e). You are the orchestrator (Fable 5.2). Mario asked for this explicitly: **run your own Workflow with 10 sonnet workers** (Workflow tool, `opts.model: 'sonnet'`, `isolation: 'worktree'` for every worker that edits). You review and merge their work into `lane-renovate`; workers never touch main.

## Scope: every domain, by area

Split the repo into 10 worker areas (adjust after a survey; `get_architecture` + `du`/`wc` first):
serve/ (Rust + Mojo front, minus tokenizer) · kernels/ (minus verify GEMMs) · engine host code · bench/ scripts and gates · tools/ · latentos/ + miniagi/ · embed/ + face/ + imkit/ · grammar/ json/ minja/ toml/ posix/ · cpu/ phone/ android-baro/ aio/ · docs/ (stale claims, dead links, duplicated text) + build/CI (tools/ci-checks.sh, run-tests.sh, preflight).

Per area, in this order: real bugs (with a repro or failing test first) -> dead code (prove no caller: codebase-memory `search_graph`/`trace_path`, grep, build) -> debloat (duplicate helpers, unused files, vendored copies, big artifacts) -> optimise (only with a before/after number).

## Exclusions (other live lanes; do not edit)

- lane-verify8-r2 (pane w12G:p2): the q4 verify GEMMs, `kernels/turbo_rows.mojo`, `kernels/matmul_skinny.mojo`, spec window paths in the engine.
- lane-tokup (pane w12G:p3): `serve/tokenizer.mojo`, `serve/front/text.mojo`, `serve/src/text.rs`, tokenizer tools.
- Private, never touch or cite: Metis/Kaggle/sleep files, `exchange/`, `briefs/`, `LocalTraining/`, `.work/`.
- Vendored: `uregex/` (synced from mojo-uregex), `imkit/` vendored v0.9.0: report, do not edit. `minja/` and `latentos/` are canonical here.
- Kernel files carry zero comments and zero docstrings (CLAUDE.md).

## Proof rules (a renovation that breaks one gate is a regression)

- Base receipt first: `bench/preflight.sh` on the untouched worktree, saved. Every merged batch re-runs the scoped checks; full preflight before DONE. Known non-regressions on main: none expected; record any you find on the base.
- Kernel or engine change: identity (byte test or 20-prompt forced agreement) + same-job A/B if perf is claimed; kernel change names a wavewait capture (bench/ww.sh). GPU only via `gpu-wait run --timeout S`, cap 2 HIP processes; verify8-r2 has priority: keep GPU use small.
- Deletion: name the proof of no use in the commit body. Debloat/optimise: bytes or seconds before/after in the commit body.
- One concern per commit, conventional subject + why body, pathspec only, no self-tag/Co-Authored/Assisted lines. Mistakes -> docs/rules.md + ~/Brain/SINDEX/mojo-baro.md.
- New tools in Mojo; Python only as oracle. Workers load matching skills (mojo-dev, gpu-kernels, bench-gates, memory-optimization, codebase-memory) and say which in their report.
- Workers return files (per-area report under docs/lanes/renovate/<area>.md), not long text.

## Deliverable

`docs/lanes/2026-11-25-renovate-report.md`: per area: bugs fixed (repro, commit), dead code removed (lines, proof), bytes/LOC before/after, optimisations with numbers, items found but not fixed (why). Preflight before/after. Brain dated note in ~/Brain/mojo/mojo-baro/, whiteboard card ticked. Ask Mario before merging to main. Report back: `herd tell w12G:p1 "DONE renovate -> docs/lanes/2026-11-25-renovate-report.md"` (or BLOCK with a path).

## Addendum (Mario, 2026-11-25): skills, SINDEX, tools

- Keep the skills this lane uses current: a wrong or missing step in a skill (mojo-baro, gpu-kernels, bench-gates, mojo-dev, wavewait, corewait, heaptide, ...) is fixed in its SKILL.md under ~/Brain/Skills/ the same turn, then `skilldex`.
- Every lesson or mistake -> `~/Brain/SINDEX/<domain>.md` lesson entry (Write/Edit, all fields) + docs/rules.md line.
- iTools may be fixed or extended at will when the lane needs them: edit under ~/iTools/<cat>/<tool>/, header + tool.toml same commit, `./index-gen --write`; never edit a script a running process executes.
- List the skill, SINDEX and tool changes in the report.
