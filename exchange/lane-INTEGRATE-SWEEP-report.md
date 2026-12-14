# lane-integrate-sweep report: stale-worktree sweep into main

## VERDICT
PASS · 64 cherry-picked commits (23 xfuse + 41 features missing-equivalent
commits vs main) + features/metis dirty salvage integrated; ci-checks rc=0,
preflight PASS, cargo test 241+24 pass, run-tests.sh rc=0 PASS (full GPU
suite, log .work/run-tests-integrate4.log).
-> exchange/lane-INTEGRATE-SWEEP-report.md
Open risks: gemma4.mojo and spark.mojo unions compile-unverified (no
pack-generated profile dir on this box; both engines need one to build);
test_text SKIP in lane (Ornith GGUF fixture missing on box, also red on
main today, pre-existing); wt-pipe2 dirty kernel repack excluded
(189 lines, kernels/moe.mojo + serve/q4x.mojo, needs wavewait + GPU gate,
worktree kept).

## What was there
- Already in main (0 missing by git cherry patch-id): lane-ablate-evolve,
  lane-ablate-evolve-c1, lane-fork, port/q4x-host, lane-reflex,
  lane-rowsbatch, lane-settings, feat/gemm-pipe2. No cherry-pick needed.
- Missing vs main: lane-xfuse 23 commits, lane-features 41 commits.
  Cherry-picked in order onto lane-integrate-sweep (from main 86ba5bf7);
  conflicts resolved as unions (App fuse+cascade fields, settings entries
  entry-level merge, web panels, gemma4/spark signature unions).
- Dirty salvage: features worktree 8 files (code parts applied: logit_shape,
  diskcache knob, kernel-census user, capability wording; generated docs
  regenerated instead); metis-latent-arch tracked fixes (spark pack-index
  guard, engine-pack qkn emit) + 6 untracked latent-gate files copied.
- Discarded: .work/tok4 deletion dirt in ablate/fork/reflex worktrees
  (restored before removal). Excluded: wt-pipe2 uncommitted kernel repack.
- Not touched: public/qwen4-depth3-passbanks (public twin lineage),
  lane-qwen9 (active, separate merge after this one).

## Gates (this tree, this session)
- tools/ci-checks.sh rc=0 (after settings/census/audit/index fixes).
- bench/preflight.sh PASS (48 builds, cargo; stamp after last code commit).
- cargo test (serve): 241 passed + 24 passed, 0 failed.
- ./run-tests.sh under gpu-wait rc=0: PASS all tests (state-layer ran with
  pack/engine linked from preflight build). test_text SKIP: Ornith GGUF
  fixture absent on box (pre-existing on main, not integration-caused).
- Dense engine mojo build rc=0 (serve/engine.mojo union verified).
- gemma4.mojo / spark.mojo: NOT compiled (no profile dir on box to build
  against); unions reviewed by hand, field order matched to struct order.
  GPU serve-checks owed post-merge.

## wavewait
Kernels changed vs main: kernels/fuse.mojo, kernels/logit_shape.mojo (new),
kernels/spark_feat.mojo (new), kernels/spark_kernels.mojo, kernels/slens_kernels.mojo.
Named captures: bench/ww-golden/amar_logit_shape.json and
bench/ww-golden/amar_logit_add.json (features-lane wavewait goldens,
bench/ww.sh). Fresh capture attempted this session for amar_logit_shape on
the integrated engine (.work/ww-integrate-logit/engine.log): att-capture
produced no dispatch (request-gated kernel, default one-shot never launches
it). Post-salvage correctness evidence is the f64-oracle run-tests rows
(test_logit_shape, test_fuse_psv, test_spark_feat) inside the rc=0 suite.
