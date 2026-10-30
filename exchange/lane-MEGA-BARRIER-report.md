# Megakernel barrier stall at 0x4e02c (kq pack, engine-mega11): report

Brief: `.work/briefs/mega-barrier-4e02c.md`. Lane `lane-mega-barrier` (worktree `.work/lanes/mega-barrier`), commits
331255c (prereg), 776c1ea (bench script), 500a9fc (kernel change), on top of main 67f6ead. merged to main after `lane-merge` READY.

## Verdict

- Cause found and fixed: the stall is not one late wave. It is 64 of 96 blocks with no work in the ssm delta phase.
- Fix: the kq instance moves its z projection (512 row groups) into the delta phase, on those idle blocks.
- Same-job A/B, 20 prompts, ids equal 20/20 in every arm:

| toolchain | control | candidate | gain |
|---|---|---|---|
| Mojo 1.1 (c12f003, the mega11 toolchain) | mega11 98.57 | **100.44** | +1.9% |
| Mojo 1.2 (main 67f6ead) | base 85.90 | **88.13** | +2.6% |

- `bench/mega-kq-check.sh` PASS M 20/20 on both builds (mega median 100.12 / 87.90, launch 96.04 / 98.29).
- `./run-tests.sh` under gpu-wait (lane tree, Mojo 1.2 venv, pack `.work/e11b-qwythos-pack`, engine = z1):
  exit 0, "PASS run-tests: all tests" (`exchange/receipts/mega-barrier/run-tests.log.txt`). `tools/ci-checks.sh`: exit 0.
- `bench/kq-check.sh` (q4 regression, recipe of lane report line 131: base vs z1, `.work/e11b-qwythos-pack` as the q8
  and q4 pack): PASS R 20/20. q8 / q4 megakernel code objects are byte-equal before and after.
- **Blocker, bigger than this barrier:** on Mojo 1.2 (main since 2862b3d) the kq megakernel reads 85.9 tok/s, against
  99.4 for the same source built with Mojo 1.1, and it is now SLOWER than the launch path (87.9 vs 98.3 in the same
  job). The done bar "median > mega11's 99.55" is met only by the Mojo 1.1 build (100.44). See "Open".

## 1. Receipt: what 0x4e02c is

wavewait `app .work/kq/att11/run --dispatch 4127 --causes --top 0` (receipt `att11-delta-barrier-pcs.txt`) plus
`llvm-objdump` of `hercule/2906368_gfx1100_code_object_id_30.out`:

- 0x4dba8 ... 0x4e02c is one `grid_barrier` call: the first `barrier()` (0x4dba8), thread 0's atomic add, the poll loop
  on `gen` (`global_load ... offset:4 glc` + `s_waitcnt vmcnt(0)` at **0x4dda8**, `fail` load + wait at **0x4debc**,
  `s_sleep 1`), then the trailing `barrier()` = **0x4e02c**. So the two waitcnts named in the brief are not the
  phase's own loads: they are wave 0 polling the barrier (5.8K polls).
- The code between the previous barrier (0x4939c) and 0x4dba8 is `delta_col` (131 global loads, 129 global stores,
  308 `v_fmac`, the 128-row SAll column). After 0x4e02c come `v_add_f32_dpp` warp sums: the out-norm phase.
  So 0x4e02c = the grid barrier after the delta scan, `mega.mojo` `ssm_phases` stamp pbase+5.
- No pc of `delta_col` ran on the traced SIMD: only the barrier pcs have run counts (96 = 4 waves x 24 ssm layers;
  48 for the thread-0 path = wave 0 of 2 blocks). The traced SIMD holds 2 waves each of two blocks with
  `bid >= NH_V`.

Who does what in that phase (`G = 96`, 256 threads = 8 waves per block, `NH_V = 32`, `SSTATE = 128`):

```
blocks 0..31   waves 0-3: delta_col, one column j of head h per thread, 2 x 128 rows sequential
               waves 4-7: nothing, wait at the block barriers in the r loop
blocks 32..95  nothing: wave 0 polls the grid barrier, waves 1-7 wait at s_barrier 0x4e02c
```

The 36.3K cycles per wave per layer at 0x4e02c (max 74K) is the full delta-scan time, seen by an idle block. The
order inside `delta_col` (sequential sums over i, the launch path's order) is the identity rule, so the delta
itself cannot be split across more threads; the free resource is the 64 idle blocks.

## 2. Change (500a9fc, `kernels/mega.mojo`, +25 / -6)

z (`Zm`, 4096 rows x H) is first read by the out-norm phase, after the delta barrier. Under `KQ` only:
`GZ_IN = 0` drops the z groups from the fused qkv/z/a/b loop; after the delta loop, blocks `bid >= NH_V` run the
512 z groups in pairs (`kq_row2`, `kq_row1` for an odd tail) with stride `nblk - NH_V`, reading x from the same
per-block LDS stage (`Af`, written by `stage_rms_kq` at the start of the layer, untouched by conv / l2norm /
delta). With `nblk <= NH_V` every block runs z after its delta work. No new LDS, no new barrier.

Tried and dropped: a split knob (`-D BARO_MEGA_ZD`, z groups moved) at 384 of 512: 86.94 (1.2) and 100.17 (1.1),
both below the full move; the knob is not committed.

## 3. Numbers

p01 last-token stamps, us (one prompt, `probe-many.txt`; single-token stamps are noisy, the medians decide):

| phase | mega11 (1.1) | z1 (1.1) | base (1.2) | z1 (1.2) |
|---|---|---|---|---|
| ssm qkv+z (1>2) | 1441 / 1462 | 1116 / 1115 | 2023 / 2028 | 1432 / 1979 |
| ssm delta (4>5), z now here | 687 / 699 | 1046 / 1042 | 772 / 759 | 1025 / 1026 |
| ffn gate_up | 2719 / 2776 | 2652 / 2658 | 3168 / 3169 | 3150 / 3181 |

z on 64 blocks takes longer (~43 us per layer) than the delta it hides under (~29 us), so about a third of the moved
work still shows; the qkv phase loses more than the delta phase gains.

wavewait on fresh captures (`tools/att-capture.sh`, p01, dispatch 4127 = first megakernel dispatch, Mojo 1.2 base
vs z1, `wv-*-exposed.txt`, `wv-diff-head.txt`):

| | base | z1 |
|---|---|---|
| delta grid barrier (0x3cca4 / 0x3eb14), exposed | 1,860,150 | 658,225 |
| same, avg charged per wave per layer | 78,920 | 27,968 |
| dispatch total cycles | 135,563,798 | 124,507,780 (-8.2%) |
| SIMD idle | 20.96 M | 18.21 M |

The delta barrier went from the top stall to the third. Both captures are first-dispatch, cold clocks: compare
within the pair, not with att11.

Medians are from `toks.txt` (python): the awk median in the first version of `bench/mega-kq-ab.sh` printed wrong
numbers inside the gpu-wait job (e.g. min 85.63 where the data's min is 85.48); the committed script uses python.

## Blocker: Mojo 1.2 regressed the kq megakernel by 13%

Receipts: base11 (c12f003 built with Mojo 1.1 from `mojo-baro-archive/.venv`) has megakernel code objects
byte-equal to mega11's; the same kernel source built with Mojo 1.2 reads 85.9 vs 99.4 tok/s (p01) and every kq GEMV
phase is slower (qkv+z +38%, gate_up +15%, down +17%, attn qkv +50%; head -9%). `mega.mojo` / `gemv_kq.mojo` did not
change since the merge (c12f003). The 1.2 kq-instance loops differ (`isa-loops`: 60-wide-load loops appear, max was
36). Main's own `mega-kq-check` now has the megakernel at 87.9 vs launch 98.3: `BARO_MEGA=1` on kq packs is a loss on
main as built today. Not fixed here (cause unknown, L+, separate concern).

Environment drift found on the way: the repo `.venv` is now Mojo 1.3.0.dev2026102914 / MAX 26.8 nightly (installed
2026-10-30 00:25, owner unknown), main pins 1.2.0 and does not build with it (`expert_tier.mojo`, `json_value.mojo`).
I built with a private 1.2 venv (`.work/mega-barrier/venv`, uv, pins of uv.lock) and did not touch `.venv`.
`lane-merge` failed ci for that reason until the worktree `.venv` was linked to the 1.2 venv.

## Open

1. Mojo 1.2 kq megakernel regression (13%, see above): bisect the codegen (1.1 vs 1.2 ISA of `kq_lane_part_ld2`),
   or decide `BARO_MEGA=0` for kq packs on main until then. Design call for Mario.
2. Repo `.venv` on a nightly: restore 1.2 (`uv sync`) or record the upgrade. Owner unknown.
3. z costs ~43 us on 64 blocks vs a 29 us delta: the 4 idle waves of each delta block could take part of z between
   the r-loop barriers, or z could start in the conv / l2norm phases (on 1.1 a 384 / 512 split was not better).
4. The remaining delta-phase cost is the serial column itself (2 x 128 rows per thread, spilled addresses in the
   1.1 build); `RELOAD=True` is the known faster form but re-rolls gate_up (lane MEGA-KQ).

## Files

- Code: `kernels/mega.mojo`, `bench/mega-kq-ab.sh` (lane branch), prereg `exchange/mega-barrier-prereg-2026-10-30.md`.
- Receipts: `exchange/receipts/mega-barrier/`, raw logs `.work/mega-barrier/` (ab12, ab11, check-z1, check-z1-11,
  kqcheck, att-base, att-z1, probe-*.log, isa-*).
- Engines: `.work/mega-barrier/engine-{base,z1,zd384,zd256}` (1.2), `engine-{base11,z1-11,zd384-11,zd256-11}` (1.1).
