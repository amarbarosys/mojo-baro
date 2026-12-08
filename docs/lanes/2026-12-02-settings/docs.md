# Lane settings, task docs: report

Task: docs in order (one index, stale docs out of the way, no broken link) and the mojo-baro skill checked by script. Branch `lane-settings`,
2026-12-02. Skills loaded: mojo-baro, mojo-dev, writing-hub, harness-hub, dev-practice-hub (plus bench-gates, repo-hub and corewait, linked
because the write gate matched them).

## What landed

| piece | commit | file |
|---|---|---|
| link, index and skill-path checker | 7bcaa8d | `tools/docs-check.mojo` |
| 20 dead links fixed, 14 docs archived, archive README | 4fed7d1 | `docs/archive/`, `docs/M5-PLAN.md` |
| the index, operate skill and its settings reference | 763dc9a | `docs/README.md`, `skills/mojo-baro-operate/` |
| the mojo-baro skill (Brain repository) | 05f1c39 | `~/Brain/Skills/own/mojo-baro/SKILL.md` |

## The checker

Build: `./.venv/bin/mojo build tools/docs-check.mojo -I . -o .work/docs-check`. Commands as in the design, section 9: `links [--root DIR]`,
`index [--check]`, `skill FILE [--repo DIR]`. Output words `PASS links: N links in M files`, `PASS index: N entries`, `PASS skill: N paths in FILE`;
every miss is a `FAIL` line and the exit code is 1.

Rules beyond the design text, each needed by a real file in the tree:

- Any URL scheme is skipped (`file:///...` links in the agy review copies point into other machines' worktrees), not only http, https, mailto.
- `../../issues`, `../../pull`, `../../actions` ... in `CONTRIBUTING.md` are GitHub web paths, skipped.
- `~/` in a link is `$HOME`; a leading `/` is tried as a machine path first, then from the repo root.
- A dangling symlink counts as present (`docs/compute-index.md` points into `~/Brain`; a CI runner has no Brain).
- Code spans and fenced blocks are skipped; a fence closes only on the same character with at least the same run length.

Known-good and known-bad runs before the first verdict on the repo (scratch trees under the session scratchpad):

| tree | `links` | `index --check` | `skill` |
|---|---|---|---|
| good (6 links, 4 files, fenced and code-span ghosts, http, anchor) | PASS links: 6 links in 4 files | PASS index: 2 entries | PASS skill: 3 paths |
| bad (one broken link, one unlisted doc, one dead path) | FAIL x2, exit 1 | FAIL x2, exit 1 | FAIL, exit 1 |

For the falsifier in `tools/ci-checks.sh`: copy a tree with `docs/README.md`, one doc, one skill, add `[x](missing.md)` to the doc, run
`.work/docs-check links --root COPY`; it must print `FAIL links:` and exit 1.

## Counts

| | before | after |
|---|---|---|
| `.md` files under `docs/` (`find docs -name '*.md'`) | 388 (design measurement) | 395 on 2026-12-02 (adds the settings design doc, `docs/README.md`, `docs/archive/README.md` and this report; one symlink removed) |
| relative links checked | 110 (design oracle: 64, it skipped links with a scheme or a leading slash) | 73 (20 dead ones lost their markup) |
| broken | 39 with no scheme rule, 20 with it, all in `*.md.codex.md` review copies | 0 on the files that exist today; the index names five docs that other tasks write (below) |
| files moved to `docs/archive/` | 0 | 14 (13 review copies, `ENGINE-ROADMAP.md`) |
| files removed | 0 | 1 (a symlink to a file that was never committed) |
| index entries (`docs/README.md`) | none | one line for every doc, `index --check` reports N entries and N = `find docs -name '*.md'` minus 1 |

The design said 21 broken links; the checker found 20 after its scheme rule, none in `BASELINE.md` (the false hit was inside code, which the
checker skips) and none in `docs/plans/` outside the codex copies.

## Archive

Moved with `git mv`, same sub-path, after `git grep -n -F` of each name found no reference outside `docs/` and none in
`lane-easy:README.md` or `lane-easy:GUIDE.md`: the 13 review copies of `docs/lanes/` and `docs/plans/` (14 were tracked; one was a dangling symlink, removed; each is
listed in `docs/archive/README.md` with what replaced it) and `ENGINE-ROADMAP.md` (its own amendment: milestones 1 and 2
done, 3 rescoped; `M5-PLAN.md` named it and now points to the archive path). Frozen preregistrations name the review copies by bare file
name only; I left their text untouched and the archive README maps each name.

Three review-copy symlinks: two pointed with absolute paths into the moe-paging lane worktree (now relative links to the sibling file), one
pointed at `2026-11-21-sleep-trainer-review.agy.md`, which exists nowhere (removed).

## Judged stale and left in place

| doc | why it stays | state in the index |
|---|---|---|
| `A3-PLAN.md` | `bench/ssm-mrow-protocol.md:209`, `NEXT-PLAN.md` | see NEXT-PLAN |
| `M5-PLAN.md` | `bench/wmma-fp16-protocol.md:604` | stale: superseded 2026-09-05, see BASELINE |
| `MOE-STAGE3-PLAN.md` | `bench/moe-tier-protocol.md:148` (frozen protocol) | plain line, names the protocol |
| `NEXT-PLAN.md` | 13 references outside `docs/` | stale: 2026-09-15 draft, A2 landed 2026-09-17 |
| `P1-STATE-API.md` | 4 references by path, 11 by name outside `docs/` | stale: contract unfrozen, read STATE.md |
| `P1-FORK-TARGET.md` | 5 references outside `docs/` | plain line, says its first version was corrected |
| `PLATFORM-PLAN.md`, `plan-ailab-server.md` | 8 references each | plain lines |
| `prefill-long-ctx-2026-09-11.md` | 4 references | plain line, "not merged then" |
| `batched-harness-design.md` | no reference; I could not tell abandoned from open (the rowsbatch lane landed row batching after its 2026-09-24 status line) | plain line with its status |
| `ENGINE-DIAGNOSTIC-AUDIT.md`, `ARTIFACTS.md`, `orca27b-vram.md` | no reference outside docs, but they are current records, not plans | current truth or reference |

## The skill

`.work/docs-check skill` found three dead paths in the canonical `~/Brain/Skills/own/mojo-baro/SKILL.md` before any edit:
`~/Brain/Skills/own/rdna4-port/SKILL.md` and `rdna4-isa/SKILL.md` (both folded into the gpu-kernels hub: `references/port-rdna4.md`,
`references/isa-rdna4.md`) and `serve/front/test_text` (a build output: `run-tests.sh:62` builds `.work/test_text` from
`serve/front/test_text.mojo`). Fixed, plus: "P1-P20" is P1 to P34 (`grep '^## P' bench/PROTOCOL-RULES.md`), rules count 11 is 13 (rows for
#12, #13 added), `gguf-tokenizer-json` and `baro-tokenize` are not on PATH (built by `tools/baro` and `bench/tok-gate.sh`; rows say so),
and new rows for `.work/settings-gui`, `tools/baro-settings.sh`, `.work/docs-check`, `docs/README.md` and `docs/settings-api.md`.
Every command of Commands and Route was checked: `command -v` for `baro-clean-build pack-fit lane-prep lane-merge lane-status
gh-actions-runtime gpu-wait wavewait corewait heaptide skilldex`; flags read from `--help` or the script header (`baro-clean-build`, `lane-merge`,
`lane-status`, `pack-fit`, `bench/ww.sh`, `bench/tok-gate.sh`, `bench/report.sh`, `tools/fixture-check.sh`); every repo path tested with `-e`.
`skilldex` was refreshed after the edit (PASS, 46 own skills). `skills/mojo-baro-operate` got a "Change a setting in the browser" section and a
corrected `BARO_KVQ` read-back row and caution (read from `tools/baro` lines for `BARO_EXTRA_DFLAGS` and `serve/src/settings.rs`).

## Proposed changes to files this task does not own

- `README.md`: a "Docs" line pointing at `docs/README.md`; the Configuration table is regenerated at merge by `.work/settings-check --readme`.
- `GUIDE.md`: in "Configuration", name the browser settings page, `docs/settings-api.md` and `tools/baro-settings.sh`.
- `CONTRIBUTING.md`: its `../../issues/new?template=...` link is a GitHub web path; the checker skips it.

## Open for other tasks

`docs/README.md` names `docs/settings-api.md` and `lanes/2026-12-02-settings/{data,tooling,server,gui}.md`. Until those exist `links` and
`index --check` fail on exactly those five paths, and the skills that name `docs/settings-api.md` fail `skill` on that one path.
Dry run with the five stubbed in a scratch copy: `PASS index: 399 entries` and `find docs -name '*.md' | wc -l` minus 1 = 399.
