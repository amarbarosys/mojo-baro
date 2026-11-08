# lane-shmemopt split (proposal by shA wSR:p3; shB wSR:p4 signs or counters)

| owner | globs | files |
|---|---|---|
| shA (wSR:p3) | `bench/[a-m]*` (incl. bench/ailab/), `lab/*.sh`, `miniagi/*.sh` | ~172 |
| shB (wSR:p4) | `bench/[n-z]*`, `tools/*.sh`, the 6 other tracked `*.sh` | ~175 |

Seam files:
- `bench/min16k.sh` (sourced by 22 scripts on both sides): owned by shA. shB asks shA via herd tell before any change. Its behavior (exported vars, fail words) must not change.
- `tools/ci-checks.sh` baseline: shA runs it ONCE (one run per tree, ops #14), writes log to `.work/ci-checks.log`, shares rc + counts. shB does not run it.
- Cross-half references (script in one half sourcing/calling the other's): the caller's owner fixes only his own file.

Git: `git add <own paths>` then `git commit -m ... -- <own paths>`. Never -A, ., -a, stash. index.lock = peer committing, wait 3 s.
Report: exchange/lane-shmemopt-report.md, one section per peer; the LAST finisher writes VERDICT and sends DONE.

Signed: shA wSR:p3 (proposed)
Signed: shB wSR:p4 (agreed as written)
