# Lane features, T2 loop: report (2026-12-02)

Branch `lane-features`, worktree `mojo-baro-lanes/features`, base `652dcfd`. Skills loaded: mojo-baro, mojo-dev, bench-gates,
gpu-kernels, lanes (repo-hub linked for the commit gate). Design: `docs/design/features-lane.md` (items 3, 4, 5, 8, 12, 21).
Prereg: `bench/feat/loop/prereg.md` (commit 589f4ac, before any timed or agreement run).

STATUS: see the "Done checks" table, filled from the receipts of the last run of `bench/feat/loop/check.sh`.

## What landed

| item | where | state |
|---|---|---|
| keys scan, named refusals | `serve/feat_loop.mojo` `scan_loop`; engine single loop (`lora` refused, `spec = False` for shaping, dola, regex, think_entropy), `pair_admit` (`refuse_seqs`) | landed |
| 5 regex | `serve/grammar_rt.mojo` `compile_regex_matcher` (release False, empty-start refusal), `feat_loop.regex_arm`, engine next to the schema block | landed |
| 4 jump-forward | `grammar/matcher.mojo` `Matcher.forced` (first-byte precheck), `feat_loop.loop_after_step` + `feed_known` (rows through the prompt-replay branch), done word `gforced` | landed |
| 8 thinking budget | `feat_loop.Think` and `loop_after_step`, entropy through `amar_fuse_stats` (`entropy_row0`), done words `think_tokens`, `think_forced` | landed |
| 3, 12 drafts on dense | engine (proposal block next to the DFlash2 one, `cfg_ng` for steps that carry a proposal), `serve/suffix.mojo`, `feat_loop.draft_propose`, done word `draft_src` | landed |
| 21 priority, preemption | `feat_loop.pop_best` / `sort_priority` / `cont_line`, engine `seqs_preempt`, `Chain.unpin_at` (`serve/prefix.mojo`), done word `preempted` | landed |

## Deviations from the design

RESULTS-PLACEHOLDER
