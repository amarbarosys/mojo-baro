# lane-turbo report (2026-11-16)

Two turbo_rows rounds on the window-path Q4_0 GEMV, both closed as KILLED; nothing changes the default path.

- `1ffa2e6` round B1 killed: A rows staged as f32 in LDS passed the byte test but ran 0.23x (LDS per block doubles, one
  block per CU). Rule in docs/rules.md.
- `b0eec80` energy-run adds `max_energy_range_uj` when the RAPL counter wraps (cpu_W read -2789 before).
- `0794e96` round A preregistration: teacher-forced top-1 >= 99% on the stable set, cosine >= 0.999, kernel test, speed
  only after the gate, kill if m = 3 is not faster on both shapes.
- `f9132c7` `amar_turbo_rows_q8[PRE]`: int8 A rows + f16 scale per 32-block, sudot4 against the nibbles; PRE=False
  quantizes while staging, PRE=True stages amar_quantize_q8_rows output. `kernels/test_turbo_rows_q8.mojo`: arms
  bit-identical, both within 1e-5 of an exact int8 host reference, nibble-shift mutant caught. In run-tests.sh.
- `642ae94` `-D BARO_TURBO_Q8=1` (default 0, registered experimental in `49c5679`) routes gemm_turbo to it.
- `76a5497` bench arms Q8LDS (ABL 30) and Q8PRE (ABL 31, timed with its quantize launch).
- `b32baa1`, `02e6b18` result and mechanism, `docs/lanes/2026-11-16-turbo-roundA-prereg.md`.

Result (9B q4 pack; the 27B pack is gone after the ~/Models trim):
agreement 1271/1280 = 99.30% vs same-arm repeat 1280/1280 (item 1 PASS; cosine item UNVERIFIED, no tool on the path).
Speed at m = 3, median us: ffn_gate shipped 89.2 / PRE 106.0 / LDS 119.8; ffn_down 88.6 / 106.6 / 125.1 -> KILLED.
Mechanism: VGPR suspect refuted (77 vs 139 VGPRs); the PRE loop is latency-bound (s_waitcnt + s_delay_alu, no VOPD).
Reopen only with A-word LDS loads batched ahead of independent dot chains (inference-kernels skill line).

Wavewait (`bench/ww.sh amar_turbo_rows_q8 .work/roundA/engine-q1 .work/engine-pack-q4 ...`, BARO_MEGA=0, PASS): LDS 36.7% of
cycles, waitcnt lgkmcnt 23.7%, vmcnt 6.2%; top stalls `ds_store_2addr_b32` / `ds_load_2addr_b32`: the int8 stage compiled
to 4-byte LDS pairs, not b128 (alignment not proven). Reopen lead: make the 48 B stage provably 16 B aligned -> b128.

Receipts: `exchange/receipts/turbo/` (force-ab results + arm, repeat, bench lines, isa-hot table).
Checks: ci-checks PASS after merging main; preflight and run-tests below.
