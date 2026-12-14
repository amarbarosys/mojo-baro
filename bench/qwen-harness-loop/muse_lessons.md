# Muse consolidated lessons (fast sleep memory)

Seeded 2026-12-14 from measured receipts. The sleep loop appends; `muse_lessons.best.md`
is the best-score snapshot. Injection is bounded (tail, ~1200 chars) by muse_sleep_loop.py.

## lesson seed-dflash-broken 2026-12-14 07:43
- wrong: native mojo DFlash2 measured 18.9 tok/s, 120/1951 accepted (6%), verify_s 12.2s of 13.5s total. Slower than plain mojo (31.5) and llama base (40.5).
- fix: native DFlash2 is bench-only behind MUSE_ALLOW_BROKEN_DFLASH=1 until acceptance and verify cost match llama.cpp (175/1183, 67.0 tok/s). Never the default.

## lesson seed-prefill-win 2026-12-14 07:43
- wrong: old receipt claimed mojo prefill 83 tok/s; current binary measures 156 tok/s (0.436s/68 tok, WMMA prefill + lowreg rows).
- fix: re-measure after every kernel change; stale receipts in .work/muse-glimmer/bench-256 are superseded by bench-256b logs. Decode (31.5) is now the mojo bottleneck, not prefill.

## lesson seed-sampling 2026-12-14
- wrong: weak one-off loop served muse at --temp 0.6 with no health read-back (deleted ask_muse.sh).
- fix: server defaults come from generation_config (temp 1.0, top_p 0.95, top_k 64 via muse_champion.env); gates send temperature=0 explicitly per request.

## lesson seed-subscript-normalize 2026-12-14 07:51
- wrong: loop marked correct answer H₂O (unicode subscript) as FAIL vs check H2O; auto-lessons chased format the model already had right.
- fix: passes() NFKC-normalizes both sides (subscript digits fold to ASCII). Judge content, not glyphs.

## lesson muse-2pass-insert 2026-12-14
- wrong: muse-coder inserted ATTN_2PASS block before var declarations (h/T/t_start/qs/red undefined there), duplicated `var t0`, left abortive placeholder loop with sum(e) and wrong V accumulation (own e instead of scores[j]).
- fix: insert comptime branch AFTER declarations, just before online loop; exactly two loops (pass1 max+sumexp via existing warp reductions, pass2 recompute scores into shared scores[] then same V accumulation with fixed m_run/l_run, no rescale); single t0 reused.

## lesson muse-2pass-block-coordinator-fix 2026-12-14
- wrong: muse insert used undeclared vars, duplicate t0, placeholder loops; correction edits failed on whitespace for ~1h.
- fix: coordinator replaced block with self-contained two-pass branch (own declarations after `comptime if`), builds verified (engine d3041288, engine-2pass c82b9a8e). Lesson for muse: anchor edits on short unique lines, re-read file after failed edit before retrying blindly.

## lesson muse-2pass-refuted 2026-12-14
- wrong: two-pass softmax hypothesis (muse #2) — forced agreement identical to online softmax (229/231, 255/256, 254/256; tok/s ~31.4-32.4 both). Also muse bench command used wrong script (speed A/B) queued behind serve.
- fix: coordinator ran correct forced benches (logs parity-suite-base2/{p}-engine{,-2pass}-forced.log). Refuted list now: split-K order, seq attn dot, two-pass softmax. Remaining: GEMV dequant FMA order vs ggml vec_dot. Muse: write report from receipts, no re-bench, no kernel edits.

## lesson muse-serve-juggling 2026-12-14
- wrong: muse stops its own serve (8095) in a separate turn, then cannot think (provider retries) and cannot issue the restart/bench commands. Repeated 3x.
- fix: stop+bench+restart must be ONE bash script invocation (o2ctl stop; gpu-wait benches; setsid serve_muse.sh restart; health wait) so no LLM turn happens while serve is down. Coordinator restarts serve supervised if muse wedges.

## lesson muse-ggml-gemv-refuted 2026-12-14
- wrong: ggml-order GEMV hypothesis (Q8_1 activations + integer factored dots, coordinator implementation after muse-coder pane closed by user takeover) — forced agreement identical (229/231, 255/256, 254/256) at 19 tok/s probe speed.
- fix: refuted list now split-K order, seq attn dot, two-pass softmax, ggml GEMV grouping. Remaining: warp/tree reduce pairing + rms/rope/softmax sum orders vs ggml (bit-match all kernels = multi-kernel lane). Muse-coder pane closed by user decision; coordinator finished experiment.

## lesson muse-handicaps-sweep 2026-12-14
- wrong: three self-inflicted handicaps (user: "investigate what we do wrong"). (1) smol role = muse itself: title-gen + speculative compaction fired concurrent requests onto the single np1 slot -> 76 stream-closed events + failed compactions in muse pane log 2026-12-14. (2) agent-xl 262144 YaRN as DEFAULT: quality unproven beyond a 408/Tokyo probe, and omp compaction only fires near 240K so sessions grow unbounded and turns slow. (3) dead llama-8090/8091 providers: ECONNREFUSED noise every startup.
- fix: smol -> google/gemini-2.5-flash-lite; default agent preset back to native 131072 (no YaRN; xl/max opt-in ablations); dead providers removed; DFlash2 draft ENABLED on agent preset (loads at 131K q8, 23.0GB used, decode probe 103 tok/s short-prompt; xl/max stay draft-off, VRAM).
- rule: auxiliary roles (smol/title/compaction) never share the single-slot main model; context defaults stay at trained ctx unless a quality probe at working length passes.
