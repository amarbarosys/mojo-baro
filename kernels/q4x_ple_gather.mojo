"""q4x per-layer-embedding (PLE) row gather + dequant, device version of the
host loop in serve/q4x.mojo `ple_rows` (which dequantizes on the CPU into a
host Vec and copies it to the device once per token).

One block per (token, head): block_idx.x = head (16 heads), block_idx.y =
token row. `rows` holds the precomputed table row per (token, head) in
token-major order (the n-gram hash stays host-side, 16 modular multiplies);
`w` is the per_layer_token_embd table (bf16 / Q5_0 / IQ4_NL by GT), `out`
receives nh*pd bf16 values per token at (t*nh + hi)*pd.

GT follows the ggml type ids ple_rows branches on: 30 = bf16, 6 = Q5_0
(22-byte blocks), anything else = IQ4_NL (18-byte blocks). The dequant math
(scalar IQ4_NL table, Q5_0 high-bit plane) mirrors ple_rows exactly; with
--fp-mode contract=off the output is bit-identical to the host loop.

Gate: kernels/test_q4x_ple_gather.mojo (all three GTs vs the ple_rows math).
sm_86 verified on RTX A4000 (CUDA smoke path, same launch style as
tests/test_cuda_smoke.mojo); nothing here is vendor-specific.
"""

from std.memory import bitcast
from max.gpu import block_idx, thread_idx

from moe import f16_at

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime u8 = DType.uint8
comptime u16 = DType.uint16
comptime i32 = DType.int32
comptime UP = MutPointer[Scalar[u8], MutAnyOrigin]
comptime BP = MutPointer[Scalar[bf16], MutAnyOrigin]
comptime IP = MutPointer[Scalar[i32], MutAnyOrigin]


@always_inline
def _iq4nl_scalar(nib: Int) -> Float32:
    # The IQ4_NL codebook as the host ple_rows spells it (serve/q4x.mojo).
    if nib == 0:
        return Float32(-127)
    if nib == 1:
        return Float32(-104)
    if nib == 2:
        return Float32(-83)
    if nib == 3:
        return Float32(-65)
    if nib == 4:
        return Float32(-49)
    if nib == 5:
        return Float32(-35)
    if nib == 6:
        return Float32(-22)
    if nib == 7:
        return Float32(-10)
    if nib == 8:
        return Float32(1)
    if nib == 9:
        return Float32(13)
    if nib == 10:
        return Float32(25)
    if nib == 11:
        return Float32(38)
    if nib == 12:
        return Float32(53)
    if nib == 13:
        return Float32(69)
    if nib == 14:
        return Float32(89)
    return Float32(113)


def amar_q4x_ple_gather[GT: Int](
    w: UP, rows: IP, y: BP, rb: Int32, pd: Int32, nh: Int32
):
    var hi = Int(block_idx.x)
    var t = Int(block_idx.y)
    if hi >= Int(nh):
        return
    var rowbase = Int(rows[unsafe_offset=t * Int(nh) + hi]) * Int(rb)
    var outbase = (t * Int(nh) + hi) * Int(pd)
    var tid = Int(thread_idx.x)
    comptime if GT == 30:  # bf16 rows: 2 bytes per element
        for j in range(tid, Int(pd), 256):
            var u = UInt16(w[unsafe_offset=rowbase + 2 * j]) | (
                UInt16(w[unsafe_offset=rowbase + 2 * j + 1]) << 8
            )
            y[unsafe_offset=outbase + j] = bitcast[bf16, 1](
                SIMD[u16, 1](u)
            )[0]
    elif GT == 6:  # Q5_0: 22-byte blocks of 32 (f16 d, u32 high-bit plane, 16 nibble bytes)
        for j in range(tid, Int(pd), 256):
            var b = j // 32
            var jj = j % 32
            var base = rowbase + b * 22
            var dh = f16_at(w, base)
            var qh = UInt32(w[unsafe_offset=base + 2]) | (
                UInt32(w[unsafe_offset=base + 3]) << 8
            ) | (UInt32(w[unsafe_offset=base + 4]) << 16) | (
                UInt32(w[unsafe_offset=base + 5]) << 24
            )
            var q = Int(w[unsafe_offset=base + 6 + jj % 16])
            var hi_bit = Int((qh >> UInt32(jj)) & 1) << 4
            var x = (q & 15) + hi_bit if jj < 16 else (q >> 4) + hi_bit
            y[unsafe_offset=outbase + j] = (dh * Float32(x - 16)).cast[bf16]()
    else:  # IQ4_NL: 18-byte blocks of 32 (f16 d, 16 nibble bytes)
        for j in range(tid, Int(pd), 256):
            var b = j // 32
            var jj = j % 32
            var base = rowbase + b * 18
            var dh = f16_at(w, base)
            var q = Int(w[unsafe_offset=base + 2 + jj % 16])
            var nib = (q & 15) if jj < 16 else (q >> 4)
            y[unsafe_offset=outbase + j] = (dh * _iq4nl_scalar(nib)).cast[bf16]()
