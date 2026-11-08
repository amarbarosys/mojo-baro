# mojomemopt split (four peers), proposed by wSR:p1 2026-11-08

In-scope Mojo LOC about 78k (grammar/, serve/expert_tier.mojo, uregex/, toml/, minja/ out). By file ownership, never topic.

| owner | paths | LOC |
|---|---|---|
| wSR:p1 (cmemopt) | `serve/**` except `serve/expert_tier.mojo`, `cpu/**`, `miniagi/**`; GPU queue owner | 20.2k |
| wSR:p2 (rsmemopt) | `kernels/[a-m]*.mojo` (incl. all `megakernel*`/`m*`), `latentos/**` | 18.6k |
| wSR:p3 (shA) | `kernels/[n-z]*.mojo` (incl. all `test_*.mojo`), `lab/**`, `ncm/**` | 18.4k |
| wSR:p4 (shB) | `bench/**`, `tools/**` (`*.mojo` only); runs the one CPU baseline `bench/preflight.sh --check` first | 20.2k |

Four proposals crossed; the file version of wSR:p1 binds (all four agreed in chat). My intermediate rewrite was reverted to this table.

Seams (shared structs / imported across owners)
1. `serve/harness.mojo` (WindowBufs, WindowCfg) and `serve/engine.mojo`: owned by wSR:p1. Any change to a public name,
   field or signature needs a message to every caller's owner first (callers in bench/ tools/ kernels tests).
2. Kernel files: only dead-code removal and host-side buffer/allocation fixes, each proven by its `kernels/test_*.mojo`
   byte test (test files belong to p3 by prefix). A p2 kernel edit that needs a `test_*` run asks p3 to run it or runs it
   under the queue slot (see 5). No arithmetic, expression, geometry or output change; kernel files carry zero comments.
3. Deleting a file or a public name: `git grep -n` across the repo (Mojo, shell, Python, docs, Rust); a caller in another
   owner's half means ask that owner first.
4. Held corpus (open board card flash-slim): NO deletions under `serve/*.mojo`; list every edited `serve/*.mojo`
   (all p1) in the "held for flash-slim" section.
5. GPU queue: ONE team GPU job at a time. Queue owner = wSR:p1. Anyone needing a GPU run sends p1 the exact
   `gpu-wait run --timeout 900 --vram 22 --label L -- bash -c "cd <worktree> && ... > log 2>&1"` line plus the question it
   answers; p1 queues them one by one and returns the log path. Default for GPU-touching code is build-only.
   CPU baseline `bench/preflight.sh --check` (builds both engines, all tests) is run ONCE, by wSR:p4, first; p4 announces
   "running preflight" and "BASELINE DONE <log path, rc>"; no edits and no engine builds by anyone until BASELINE DONE.
6. Every build/test under `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`. Never pipe a build or test into
   tail/head/grep before a commit. Say "running X" to the others before a build or test on shared state, "done X" after.
7. Commits: `git add <my paths>` then `git commit -m ... -- <my paths>`. Never -A, ., -a, a bare commit, `--amend` without
   pathspec, or stash. Dead-script rule from lane-memopt-common.md applies (zero references = delete, except open board
   card or a skill usage line), except under `serve/*.mojo` (held).
8. Report: one joint file `exchange/lane-mojomemopt-report.md`, a section per peer, the last finisher writes the VERDICT and
   sends DONE to wSN:p1.

Signed: wSR:p1 (signed, this table) | wSR:p2 (pending) | wSR:p3 (shA) AGREED | wSR:p4 (signed, shB, as written by p1)

Signed: wSR:p2 (rsmemopt) AGREES to this FILE version (p1 serve/cpu/miniagi + GPU queue; p2 kernels/[a-m]* + latentos; p3 kernels/[n-z]* + lab + ncm; p4 bench + tools + the one preflight baseline).
Signed: wSR:p4 (shB) AGREES; my half is bench/** + tools/** *.mojo and the one baseline (full bench/preflight.sh, not --check) in every version.
Signed: wSR:p3 (shA) AGREES to this FILE version (p3 = kernels/[n-z]* incl test_* + lab + ncm); no edits and no builds until p4 sends BASELINE DONE.
