# port/q4x-host merge/conflict resolution (2026-12-08)

## Scope
- Lane: `port/q4x-host` (`/home/mario/Projects/mojo/mojo-baro-lanes/q4x-host`)
- Base before merge: `e41b57a bench(q4x): GPU-idle timeline, rows trace, H2D probe, preregs and lane reports` (2 commits ahead of old main)
- Action: merged `main` and resolved conflicts.

## Conflicts resolved
- `bench/q4x-ab.sh`: kept `main` default GGUF (`UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-BARO-d37ec15-00001-of-00003.gguf`). Dropped stale gsq Q2_0 default.
- `bench/q4x-rows-trace.sh`: same default-GGUF resolution (kept `main`).
- `serve/q4x.mojo`:
  - kept `main` init block: `Q4X_DEVARG` default on for IS_35B, paged/force_slow/nosync fields, `rt_lib()/rt_name()` HIP registration, paged-aware madvise/register.
  - removed stale HEAD host-side tile-build/staging-copy block (conflicted with main fast-path structure); kept main fast-path (`amar_q4x_build_tiles` + nosync miss flag) and fallback path.
  - kept `main` nosync miss-flag checks in `step_id` (memset/check miss_flag_d around forward/head).
  - kept `main` `Q4X_STOP` handling.

## Evidence
- merge commit: `40052c2 merge main into port/q4x-host (resolve q4x conflicts)` (worktree branch)
- conflict markers check: `rg -n "^<<<<<<<|^=======|^>>>>>>>" bench/q4x-ab.sh bench/q4x-rows-trace.sh serve/q4x.mojo` => no matches.

## Remaining / not verified
- Full `tools/ci-checks.sh` running during this pass (result pending).
- Prior known failures before this merge: bento drift, latentos standalone reference gate, latent binding parity gate; no preflight stamp.
- No GPU perf/parity gate run after merge resolution in this pass.
