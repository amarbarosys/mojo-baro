# lane-barrier report (2026-11-16)

Started as "fewer grid barriers"; step 0 showed spec k=2 decode runs the launch path (BARO_MEGA_WIN off; window
megakernel 0.63x when on), so the lever moved. Kernel trace (rocprofv3, `exchange/receipts/barrier/`): q4 GEMV
`amar_turbo_rows` ~78% of decode GPU time, the MTP draft head over the full 248320 vocab ~5%.

- `1cc87c5`, `fc5b17a` BARO_MEGA_PROF: megakernel per-phase stamps printed after a request (debug, registered).
- `7dbab72` FR-Spec draft head on by default (BARO_FR=1), 62080-id table `bench/fr/qwen35-ids-62080.txt` from an 8.4M-token
  corpus. q4-head pack, 20-prompt A/B: 168.75 -> 183.59 tok/s (1.088x), identity 20/20; GPU J/tok 1.29 -> 1.15 (-10.6%).
- `fb27426` fr-draft supports q8 heads (rows requantized to q4); q4 path byte-identical. Serving pack (q8): +9.6% tok/s,
  -9.6% GPU J/tok, ids equal, acceptance -3.7 pt (misses the old P-FR4 -3 pt bar; reported, not re-cut).
- `b2c1ed9` tools/baro adds the FR head to qwen35 packs once; verified on the cached Qwythos serving pack.
- Not changed: the identity reference pack `.work/engine-pack-q4` (tests and pack.sha256 stay valid).

Checks: preflight PASS (see below), run-tests (see below). Measured with energy-run (hwmon + RAPL), ab-resident,
rocprofv3 kernel trace; LACT AI-2500-uv125.
- preflight PASS 90e583564aee; run-tests: FAIL: 0 (none) PASS run-tests: all tests, pack .work/engine-pack-q4 
