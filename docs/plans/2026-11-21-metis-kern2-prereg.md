# metis-kern part 2, K1: predictions frozen before the first run (2026-11-21)

Arms (build switch `LAT_FY`, trainer q2048r define line, S2048 b8, LACT Training-Metis): `b0` FY=0 (part 1 kernels),
`y7` FY=7 (flash_fwd8t_k, flash_dq8t_k, flash_dkv8t_k: scores transposed, P / dS packed into the WMMA operand in
registers, v_permlanex16 for the cross-half move), `y15` FY=15 (y7 + tile threads take 2 adjacent rows, 4-byte
transposed LDS stores), `m7` FX=5 FY=7 (mutant). Reference `q2048r` (main).

ISA receipt before the run (tools/isa-receipt.py, per key or query tile, old -> y7): LDS-class instructions fwd 186 -> 82
(64 ds_bpermute, 32 2-byte stores, 8 loads gone), dq 152 -> 116, dkv 244 -> 164. VGPR fwd 202 -> 194, dq 213 -> 245,
dkv 229 -> 255, 0 spills. LDS bytes 36,864 -> 18,432, 33,792 -> 27,648, 49,152 -> 36,864.

Gate: `miniagi/latent/flash8-ab.sh`, bar = params.f32 byte-equal to q2048r after 6 updates (no tolerance), mutant differs.
Predictions, mean us per launch against b0 in the same job (noise between same-code binaries was 1.7 to 6% in part 1):
- flash_fwd8_k: -20 to -35% (LDS issue + LDS wait were 68% of wave cycles, 56% of the LDS instructions go).
- flash_dq8_k: -5 to -15%. Risk: 245 VGPR (5 waves per SIMD by the 24-register granule, was 7).
- flash_dkv8_k: -5 to +5%. 64 more global loads per query tile (lse, dl per accumulator row) against 80 fewer LDS
  instructions; 255 VGPR.
- y15 over y7: 0 to -5% per kernel.
A miss means find the limiter (wavewait, two captures, quiet card), not drop. Fused backward (brief K1.1): see the
report; the bytes arithmetic is done before any build.
