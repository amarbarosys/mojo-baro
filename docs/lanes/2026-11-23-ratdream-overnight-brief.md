# Overnight lane: STaR rationale dreams for Metis (2026-11-23, about 6 h)

Mario sleeps. Deliverable: `docs/lanes/2026-11-23-ratdream-report.md`, a `~/Brain/LocalTraining/README.md` line and a
dated Brain note `~/Brain/mojo/mojo-baro/2026-11-23-ratdream.md`, all committed by pathspec. Write for a morning read.

## Skills to load first
`training`, `latent`, `bench-gates`, `ops`, `lanes` (SKILL.md under `.claude/skills/`). Read
`.claude/protocols/model-training/README.md` before any training run (repo rule).

## State at hand-off
- Script: `miniagi/latent/metis-ratdream.sh` (rows, rat, check, dream, phase). Extractor: `miniagi/latent/fable-steps.jq`.
- Writer: omp `openrouter/nvidia/nemotron-3.5-lightning:free`, thinking low. It is an NVIDIA open model, and only it writes training text.
- Running now in herdr pane `w114:p1`: `.work/ratdream/go.sh` = phase claude-fable into `.work/ratdream/fable`, then phase
  claude-opus into `.work/ratdream/opus`. Log: `.work/ratdream/run.log`. Each stage caches per row and resumes.
- Smoke test (5 fable rows): 5/5 rationales. The check is strict on tool + key. Lightning wrote `bash` in lower case (now case-folded).

## Mario's answers (binding)
1. Train from the **r2x0** params, with a **control**. Arm R = the kept rationale dreams. Arm C = the same rows with the
   `<think>` block removed (bare tool call), padded to the same token count. Score both on phonegate, same seeds. Freeze the prereg by commit first.
2. GPU **shared**: gpu-wait with `--timeout`, cap 2 co-runs (memory gpu-wait-cap-2-corun). Never 4+ HIP processes.
3. Opus: a **5,000-row seeded sample** (seed 1) of `.work/ratdream/opus/rows.jsonl`, not all 23,407. Cut `rows.jsonl`
   to 5k after the opus `rows` stage and before `rat` runs (stop go.sh between the stages if needed).
4. Backends: omp, codex (`gpt-6.2-astra`, `-c model_reasoning_effort=low`) and agy (latest model, low effort). Use codex and agy as the
   two **blind checkers** (santa-method: two independent reviewers). Keep a row only when both name the right tool + key. The writer stays omp.
   Run every model CLI from an empty cwd with extensions off (`.work/ratdream/.omp-cwd`).

## Hazard
During the first omp runs, `.md` files opened in Mario's browser; the cause is not found. If a run opens a browser tab, stop
that backend and note it. Never xdg-open anything tonight.

## Things not tried yet (pick by cost, after R vs C)
- Rationale length arm (1 sentence vs 5).
- Checker strictness: keep by one checker vs both. Measure how often codex and agy agree.
- Fable-only vs opus-only vs mixed dreams at equal tokens.
- Rationale dreams mixed into the r2 sleep corpus (x0 pool) vs alone.

## Rules
16K floor on every model run (SLOT/MAXTOK). Receipts: read back START_PARAMS and the corpus sha in each arm log (P1).
No minimum-gain bar; a miss means optimize. The report says stub, fake or real for each claim (P31). HM/1 report to the parent pane:
`herd tell <parent> "DONE ratdream -> docs/lanes/2026-11-23-ratdream-report.md"`.
