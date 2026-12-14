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
