# Archive

Docs that were superseded or abandoned. Each moved with `git mv` to the same sub-path under `docs/archive/`. A doc moved here only when no
file outside `docs/` named it (`git grep -F`), so no code comment, setting text, protocol or `CLAUDE.md` line points at an old path.
Frozen preregistrations name these files by their bare file name; this table maps each name to its new place.

The links inside the moved files were repaired for the extra directory level. Links to `.work/` artifacts that are gone are plain text
followed by "(not kept)".

## Partner review copies

Codex and agy reviews of the preregistrations and reports below. The final documents below carry the outcome (the moe-paging, sleep-trainer and tool-parity ones name the reviews);
the copies are history, kept for the audit trail.

| file now in `archive/` | was | replaced by |
|---|---|---|
| `lanes/2026-11-21-moe-paging-prereg.md.codex.md` | `docs/lanes/` | review folded into [the frozen prereg](../lanes/2026-11-21-moe-paging-prereg.md) |
| `lanes/2026-11-21-moe-paging-prereg.agy.md` | `docs/lanes/` | same prereg |
| `lanes/2026-11-21-moe-paging-prereg.md.agy.md` | `docs/lanes/`, an absolute symlink into the moe-paging lane worktree | now a relative link to the file above |
| `lanes/2026-11-21-moe-paging-report.md.codex.md` | `docs/lanes/` | [the lane report](../lanes/2026-11-21-moe-paging-report.md) |
| `lanes/2026-11-21-moe-paging-report.agy.md` | `docs/lanes/` | same report |
| `lanes/2026-11-21-moe-paging-report.md.agy.md` | `docs/lanes/`, an absolute symlink into the moe-paging lane worktree | now a relative link to the file above |
| `lanes/2026-11-21-sleep-trainer-review.md.codex.md` | `docs/lanes/` | [the sleep-trainer report](../lanes/2026-11-21-sleep-trainer-report.md), section "Partner review" |
| `lanes/2026-11-21-tool-parity-report.md.codex.md` | `docs/lanes/` | [the tool-parity report](../lanes/2026-11-21-tool-parity-report.md) |
| `lanes/2026-11-21-tool-parity-report.agy.md` | `docs/lanes/` | same report |
| `plans/2026-11-21-metis-sleep-loop.md.codex.md` | `docs/plans/` | [sleep prereg](../plans/2026-11-21-metis-sleep-prereg.md), which lists both reviews |
| `plans/2026-11-21-metis-sleep-loop.agy.md` | `docs/plans/` | same prereg |
| `plans/2026-11-21-tool-parity-prereg.md.codex.md` | `docs/plans/` | [tool-parity prereg](../plans/2026-11-21-tool-parity-prereg.md) |
| `plans/2026-11-21-tool-parity-prereg.agy.md` | `docs/plans/` | same prereg |

Removed, not moved: `docs/lanes/2026-11-21-sleep-trainer-review.md.agy.md`, a symlink to `2026-11-21-sleep-trainer-review.agy.md`, a file
that was never committed. It held no content.

## Roadmap

| file now in `archive/` | was | replaced by |
|---|---|---|
| `ENGINE-ROADMAP.md` | `docs/ENGINE-ROADMAP.md` | its own amendment says milestones 1 and 2 are done and 3 was rescoped; current numbers and open work are in [BASELINE](../BASELINE.md) and [M5-PLAN](../M5-PLAN.md), which now points here |
