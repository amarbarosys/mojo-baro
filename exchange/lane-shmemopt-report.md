## VERDICT
PASS · baseline vs final on the merged tree: `bash -n` 0 failures before and after (346 files -> 263 after both peers' deletions); `tools/ci-checks.sh` rc=1 with 22 OK and 1 FAIL (vendored uregex drift, pre-existing) before and after; shellcheck `-S warning` 149 -> 111 over all files (shA 66 -> 43, shB 83 -> 68), the drop is deleted files. No GPU script was run.
commits: 20 (shA 10, shB 10) · deleted LOC: shA 2,123 + shB 2,050 = 4,173 (shB net over its 174 `*.sh`: 11,825 -> 9,978) · bugs fixed: shA 7 sites in 6 scripts + 1 temp-file rule; shB 3 gates that always returned rc 0 + 6 scripts with /tmp scratch · memory wins: none · speed wins: 1 (shA gate-scope.sh 4.5-5.4 s -> 0.30-0.48 s, +5 LOC)
stale candidates kept (rule exceptions): a3-wire-gate.sh (open card), mega2-pair-gate.sh, mega2-pair-stagger.sh (skill usage lines), ruler/score-arm.sh, p4-discriminator.sh, p4-igpu-load.sh, test-gguf-check.sh (skill mentions), tests/gate-scope-selftest.sh (verifier of a live gate; boss decides)
open risks: GPU scripts edited under `bash -n` + shellcheck only (listed in shB "Not verified"); gate boilerplate duplication (~60-100 LOC) left because merging needs GPU gate runs; the first ci-checks run after the deletions misses its cache key once.

# Lane shmemopt report

Split: `exchange/lane-shmemopt-split.md` (shA = bench/[a-m]*, lab, miniagi; shB = bench/[n-z]*, tools, others; seam bench/min16k.sh = shA, unchanged).
Worktree `/home/mario/Projects/mojo/mojo-baro-lanes/shmemopt`, branch `lane-shmemopt`, base `b1ca7fd`.

## shA (wSR:p3)

### skills read
memory-optimization/SKILL.md, ops/SKILL.md + rules.md (#1-#37), bench-gates/SKILL.md + rules.md (head, #1-#14 read; the rest skimmed via truncated output), teamson/SKILL.md, lanes/SKILL.md + rules.md (#34-#40 read; #1-#33 truncated in output, not read in full). lane-memopt-common.md FOCUS and Dead-script sections read after the boss re-sent them.

### shA result
commits: 10 (shA) · deleted LOC: 2,066 in 46 dead scripts + 57 in the cleanup dedupe = 2,123 (`git diff --shortstat b1ca7fd HEAD` over my original 172 paths: 57 files, +42 / -2160) · bugs fixed: 7 sites in 6 scripts + 1 temp-file rule (3 scripts) · speed win: 1 (gate-scope.sh)
stale candidates kept (dead-script rule exceptions): `bench/a3-wire-gate.sh` (named on an OPEN whiteboard card, line 253), `bench/mega2-pair-gate.sh` (skill inference-kernels/SKILL.md:115 names it as the gate), `bench/mega2-pair-stagger.sh` (gpu-lane-budget/SKILL.md:94, `mega2-pair-stagger.sh TAIL=3`). I kept the last two on a judgment: both are mentions that read as a way to run them, not a pure history line. Delete if the boss reads them as history.
open risks: see "Not verified" below.

### Baseline (my 172 files, before any edit)
- `bash -n`: 0 failures of 172 (shB: 0 of 346).
- shellcheck `-S warning`: 66 findings: SC2046 18, SC2034 12, SC2164 11, SC2206 7, SC2010 6, SC1007 4, SC2154 3, SC2318/SC2155/SC2125/SC2124/SC1010 1 each. Log `.work/shA-shellcheck.txt`. Most are style (cd without `|| exit` under `set -e`, loop counters unused). SC2318 at c19-agree.sh:22 is a false positive (bash assigns `n` before `p=$((n-1))` in one `local`).
- `tools/ci-checks.sh` (systemd-run MemoryMax=8G): rc=1, 22 OK, 1 FAIL, 516.13 s, 2,988,680 KB peak. The one FAIL: `uregex: drifted from /home/mario/Projects/mojo/mojo-uregex/src/uregex: parser.mojo pattern.mojo vm.mojo` (vendored, out of scope, pre-existing). Log `.work/ci-checks.log`.

### Final (my files)
- Files: 172 -> 126. `bash -n`: 0 failures. shellcheck `-S warning`: 66 -> 43 (the drop is the 46 deleted files; I did not fix style warnings).
- CPU selftest `bench/tests/gate-scope-selftest.sh`: PASS 7/7 after the perf commit.
- Final `tools/ci-checks.sh`: NOT RUN by me (516 s; the tree is still moving under shB). Left to the last finisher.

### Commits (mine)
| sha | what | evidence |
|---|---|---|
| 58d65a9 | fix fp16-templates.sh: `set -euo pipefail` | `(echo '{}'; exit 3) \| grep '^{' >/dev/null` rc 0 before, 3 after; the two bench pipes could hide a dead bench. LOC 0 net. |
| a691f3b | fix build-variant.sh, fp16-sizes.sh: `mktemp -p .work` | the only copy of the sed-edited tracked source sat in /tmp. LOC 0 net. |
| 10e39b0 | perf gate-scope.sh: map read once, no `$(rank)` fork | hot path: per-file loop. input 2,311 files: 4.5-5.4 s -> 0.30-0.48 s, 5.9 -> 6.0 MB; output byte-identical (cmp); selftest 7/7. LOC +5 (19 lines changed: +12 -7). Done before the FOCUS message; it is a speed win on a CPU tool, not the LLM path, and it grows LOC. Revert it if the boss wants LOC strictly down. |
| e41051a | fix ab-resident.sh: `{ grep ... \|\| true; }` on two lines, delete a no-op statement | a log with no `tok/s_gen` or `GENERATED` line ended the script silently under `set -euo pipefail` before the FAIL check; now it reaches `FAIL label: n of want requests done`. The deleted `grep \| md5sum --tag >/dev/null` wrote nothing. LOC 0 net. |
| c9a9c2c | fix 4 gates: maxtok-default-smoke.sh:35, kq-prefill-stint.sh:25, lab/wavegroup/tools/stint.sh:24, check-cpu-layer.sh:33 | same silent-exit defect before an explicit `fail`; reproduced on a stand-in (exit 1, no message -> `FAIL start`). LOC 0 net. maxtok-default-smoke.sh was deleted later by the dead-script group (it had zero references); the fix commit stays in history. |
| c129a46 | delete 8 `bench/ailab/*.sh` | 378 LOC |
| 5b274c2 | delete 27 `bench/*.sh` | 1,456 LOC |
| 695faae | delete 3 `lab/wavegroup/**/*.sh` | 55 LOC |
| a006840 | delete 8 `miniagi/latent/*.sh` | 177 LOC |
| 9952cd3 | refactor ckpt-s4.sh, ckpt-share.sh, checkpoint-api.sh: one INT/TERM/KILL loop in `cleanup()` | same 34-line function (md5 db6186ce) in all three; 634 -> 577 LOC (-57). Stand-in with two setsid groups, one ignoring INT/TERM: old and new both `alive_before=2 survivors=0 cleanup_s=20.8`. |

(c9a9c2c's body says "bench 4 files: 69+... same before/after", a stray fragment from drafting; the numbers that matter are 4 lines changed, 0 net.)

Dead-script check used per file: `git grep -lF <basename>` over the tree minus `exchange/` and `docs/receipts`, zero other files; stems checked word-bounded (hits were prose such as "own-identity", "r1", "rules", "flash-slim" the tool, not the script); whiteboard open cards (`- [ ]`) and `~/Brain/Skills` grepped per basename. Hits in `_hubs/*.tsv` ledger indexes and in imported skills with colliding names (`r1.sh`, `rules.sh`) were not usage lines. One glob reference exists: `docs/design/multi-session-serve.md:78` names `bench/ailab/*.sh` as the future gate location (a plan, not an invocation).

### Findings not changed
- Near-duplicate gates with their own verdict logic, left alone (merge risk against receipts the board cites): `bench/c19-agree.sh` / `bench/kvc-agree.sh` (126 differing lines of about 130), `bench/moe-prefill-agree.sh` / `bench/moe-prefill-identity.sh`, `bench/ckpt-s4.sh` / `bench/ckpt-share.sh` (distinct S4/S1 gates).
- 6 sites in 4 scripts pipe into `grep -q` or `head` under pipefail (`ss -ltn | grep -q`, `curl | grep -q`, `ls | head -1`). SIGPIPE can only bite on output larger than the pipe buffer; none of these produce that. Not fixed.
- `bench/crew-handoff.sh:70` assigns `ck=$(curl -X POST .../v1/checkpoints ...)` and never reads it. The POST has a side effect (creates a checkpoint), so I did not delete it.
- `bench/fp16-templates.sh:9` kills any running llama-server before the sweep and restores it on exit only if `LLAMA_SERVER_CMDLINE` is set. Existing behavior, documented in the header.

### Not verified
- No GPU script was run; every GPU-script change is `bash -n` plus a stand-in reproduction of the pattern, not an end-to-end run.
- Final `tools/ci-checks.sh` after the deletions is not run (see above). Zero-reference was checked by grep, not by the check that resolves every referenced path.
- A stray message "x" went from my pane to wSN:p1 early in the session (a mistaken command); I retracted it by message.

## shB (wSR:p4)
(shB writes this section.)

## shB (wSR:p4)

### skills read
memory-optimization/SKILL.md, ops/SKILL.md + rules.md (#1-#37), bench-gates/SKILL.md + rules.md (#1-#54), teamson/SKILL.md, lanes/SKILL.md + rules.md (#1-#40), lane-memopt-common.md incl. FOCUS and Dead-script sections (re-read after the boss message).

### shB result
commits: 10 · deleted LOC: 2,050 in 39 files (37 shell scripts 1,850 + 1 python oracle 149 + 1 prompt 51) · bugs fixed: 2 commits (3 gates that always returned rc 0; 6 scripts with scratch dirs in the system temp dir) · memory wins: none (shell lane; no hot path with a >5% byte win found) · speed wins: none committed (see "Measured, not committed")
net LOC over my 174 original `*.sh`: 11,825 -> 9,978 (-1,847), `git show b1ca7fd:<f> | wc -l` summed vs `wc -l` now.
stale candidates kept (dead-script exceptions): `bench/ruler/score-arm.sh` (ruler-baseline/SKILL.md:28 usage line), `bench/p4-discriminator.sh` and `bench/p4-igpu-load.sh` (determinism-triage/SKILL.md:39,66 name them as the implementation of the method; judgment call, history-ish), `tools/test-gguf-check.sh` (self-describing-model/SKILL.md:110 names it as the gate), `bench/tests/gate-scope-selftest.sh` (zero refs, but it is the committed verifier of the live `bench/gate-scope.sh`, shA's file: deleting a verifier of a live gate is the wrong direction; boss decides).
open risks: see "Not verified".

### Baseline (my 174 files, before any edit)
- `bash -n`: 0 failures of 346 (whole list), 0 of 174 mine.
- shellcheck `-S warning` on my 174: 83 findings: SC2046 28, SC2164 19, SC2034 15, SC2206 6, SC2154 5, SC2155 3, SC1007 2, SC2098/SC2097/SC2053/SC2024/SC2010 1 each. Log `.work/shb/sc-mine.log`. Most are style or false positives (`eval`-assigned vars in loop-gate.sh, `FIND=` empty assignment in vero-persona-pin.sh).
- `tools/ci-checks.sh`: run once by shA (rc=1, 22 OK, 1 FAIL uregex drift, 516 s). Not run by me before the edits.

### Final (my files)
- Files: 174 -> 137 `*.sh` (plus 2 non-shell deleted). `bash -n`: 0 failures. shellcheck `-S warning`: 83 -> 68 (deleted files; I did not fix style warnings; the SC2034 count is 15 -> 6 of which 6 are loop counters).
- Final `tools/ci-checks.sh` on the merged tree: rc=1, 22 OK, 1 FAIL (`uregex: drifted ... parser.mojo pattern.mojo vm.mojo`, same as the baseline), 101.18 s, 398,472 KB peak, under `systemd-run MemoryMax=8G`. Log `.work/shb/ci-final.log`. `shell scripts parse`: OK 263 scripts (every remaining tracked `*.sh` passes `bash -n`). Faster than shA's 516 s baseline (cause not isolated; log shows no `(cached pass)` lines, a warm Mojo build cache is the likely reason); not a like-for-like timing.

### Commits (mine)
| sha | what | evidence |
|---|---|---|
| dc8495f | fix baro-serve-gate.sh, baro-serve-chat-check.sh, merge-gate.sh: exit non-zero when a step fails | all three printed FAIL and returned 0 (last command an echo). Before: `baro-serve-gate.sh OUT bad.gguf` -> `FAIL bad: meta`, rc 0; chat-check with a stub `baro` that exits 1 -> `RESULT FAIL 1`, rc 0; merge-gate in an empty tree -> 10 steps `exit 127`, rc 0. After: rc 1 in all three, pass path rc 0, output lines unchanged. GPU-free (bad file, stubs in `.work/shb/fx`). LOC +11 -5. chat-check was deleted later by the dead-script group. |
| 6c7dd53 | fix 6 scripts: scratch dirs under `.work`, not /tmp | before: `TMPDIR=/nonexistent bash bench/p4-router-identity.sh --selftest` -> mktemp fails (location follows TMPDIR); after passes, dir `.work/p4ri.*` removed on exit. vero-reply-reuse run on a 2-request wire, same table. The other four are `bash -n` only (toolchain/GPU or rewrite docs/). LOC 6 -> 6. |
| 722a383 | delete 15 unreferenced bench scripts | -639 LOC. `git grep -wF <name>`: 0 hits each; no open card, no skill usage line. |
| 2d8c693 | delete 5 unreferenced tool scripts | -100 LOC |
| 2863d5f | delete bench/tests/baro-chat-live.sh | -28 LOC |
| 15ab056 | delete bench/self-design.sh, serve/prompts/orcasaq-system-b.md | -102 LOC, orphaned by the commits above |
| c0960e6 | delete 11 more bench scripts | -888 LOC, second pass after the boss rule dropped Brain notes and receipts as references |
| b45dfc4 | delete 4 more tool scripts | -144 LOC |
| b88e26c | delete tools/flash-slim-oracle.py | -149 LOC, only caller was flash-slim-check.sh |
| cc24376 | drop 7 assigned-never-read variables in 6 scripts | SC2034 7 -> 0 on those files. LOC 802 -> 799. |

The scan was repeated until dry: a third pass over my half finds only the five kept files above. A scan of repo paths named inside the deleted scripts found one more orphan (the oracle, deleted) and one test fixture (`tests/template-cases/ORIGINAL-gguf-qwen35.jinja.txt`, loaded by directory glob, kept).

### Measured, not committed (FOCUS: LOC first; these add lines)
- `tools/ci-checks.sh` codetree hash (reads `bench/gate-scope.tsv` once per file, same pattern as shA's gate-scope fix): 0.57-0.70 s -> 0.28-0.38 s, 42.8 MB -> 42.5 MB, same hash `c7a96b57...`, input 2,311 files. LOC +1. 0.3 s of a 516 s run: skipped.
- `bench/preflight.sh --check` (called by every gate): 0.67-0.77 s, 5.7 MB; hashes 28.6 MB over 2,204 files. Not touched.

### Findings left alone
- Boilerplate shared between gates: `p0b-gate1-placement.sh` / `p0b-gate2-failover.sh` / `p4-router-identity.sh` share 27-35 long lines (server start, port pick, health wait); `ornith-run.sh` / `qwythos-v2-run.sh` 25; `t3b-gate.sh` / `t3b-quad.sh` 19. A shared `bench/lib-serve.sh` would cut roughly 60-100 LOC but touches GPU gates I may not run, and the receipt greps depend on their output lines. Needs a GPU gate run per script: boss call.
- `tools/ci-checks.sh` runs `bash -n` on every tracked `*.sh` and a codetree hash that depends on file order of `git ls-files`; deleting files changes the cache key once (all `.work/ci-pass/*` entries miss on the next run).
- Scripts name files in other repos (`wavewait/tools/att-capture.sh`, `newera/tools/vero_author.sh`, `research/ncm/tools/ncm_dump.py`): they resolve outside the tree, not broken.

### Not verified
- No script that touches the GPU was run (brief). Edits to GPU scripts are `bash -n` and shellcheck only: `p0b-gate1-placement.sh`, `pipe-sweep.sh`, `q4x-serve-check.sh`, `spec-sample-ab.sh`, `vision-latent-gate.sh` (cc24376), `wmma-peak.sh` and the toolchain scripts in 6c7dd53.
- The two other `tools/ci-checks.sh` processes seen in `ps` belonged to the `cmemopt` worktree, not this tree.
