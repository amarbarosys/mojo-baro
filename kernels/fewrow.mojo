from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.math import fma
from std.memory import bitcast
from std.utils import StaticTuple
from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from arch import mma, acc_row

comptime FW_WAVES = 8
comptime FW_THREADS = FW_WAVES * WARP_SIZE
comptime u8 = DType.uint8
comptime u32 = DType.uint32
comptime f16 = DType.float16
comptime f32 = DType.float32
comptime bf16 = DType.bfloat16


@always_inline
def nib_bf16(v: SIMD[u32, 4]) -> SIMD[bf16, 16]:
    var f = bitcast[u8, 16](v).cast[f32]()
    return bitcast[bf16, 16]((bitcast[u32, 16](f) >> 16).cast[DType.uint16]())


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(FW_THREADS)))
def amar_fewrow_wmma[
    N: Int, K: Int, D: Int,
    ALayout: TensorLayout, QLayout: TensorLayout, SLayout: TensorLayout, PLayout: TensorLayout,
](
    A: TileTensor[bf16, ALayout, MutAnyOrigin],
    Q: TileTensor[u8, QLayout, MutAnyOrigin],
    S: TileTensor[f16, SLayout, MutAnyOrigin],
    Cp: TileTensor[f32, PLayout, MutAnyOrigin],
    m: Int32,
):
    comptime assert A.flat_rank == 2 and Q.flat_rank == 2 and S.flat_rank == 2 and Cp.flat_rank == 3
    comptime NB = K // 32
    comptime assert N % 16 == 0 and NB % (FW_WAVES * D) == 0
    comptime NBW = NB // FW_WAVES
    var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[FW_WAVES * 256]())
    var M = Int(m)
    var tid = Int(thread_idx.x)
    var wave = tid // WARP_SIZE
    var lane = Int(lane_id())
    var h = lane % 16
    var half = lane // 16
    var row = Int(block_idx.x) * 16 + h
    var Qb = Q.vectorize[1, 16]()
    var Av = A.vectorize[1, 16]()
    var live = h < M
    var tot = SIMD[f32, 8](0)
    var ones = SIMD[bf16, 16](1)
    var b0 = wave * NBW
    for c in range(0, NBW, D):
        var qb = Array[SIMD[u8, 16], D](uninitialized=True)
        var sd = Array[Scalar[f16], D](uninitialized=True)
        var alo = Array[SIMD[bf16, 16], D](uninitialized=True)
        var ahi = Array[SIMD[bf16, 16], D](uninitialized=True)
        comptime for u in range(D):
            var blk = b0 + c + u
            qb[u] = rebind[SIMD[u8, 16]](Qb[row, blk])
            sd[u] = rebind[Scalar[f16]](S[row, blk])
            if live:
                alo[u] = rebind[SIMD[bf16, 16]](Av[h, blk * 2])
                ahi[u] = rebind[SIMD[bf16, 16]](Av[h, blk * 2 + 1])
            else:
                alo[u] = SIMD[bf16, 16](0)
                ahi[u] = SIMD[bf16, 16](0)
        comptime for u in range(D):
            var w32 = bitcast[u32, 4](qb[u])
            var lo = nib_bf16(w32 & 0x0F0F0F0F)
            var hi = nib_bf16((w32 >> 4) & 0x0F0F0F0F)
            var t = SIMD[f32, 8](0)
            mma(t, alo[u], lo, SIMD[f32, 8](0))
            var t2 = SIMD[f32, 8](0)
            mma(t2, ahi[u], hi, t)
            var c1 = SIMD[f32, 8](0)
            mma(c1, alo[u], ones, SIMD[f32, 8](0))
            var c2 = SIMD[f32, 8](0)
            mma(c2, ahi[u], ones, c1)
            var dl = SIMD[f32, 8](sd[u].cast[f32]())
            tot = fma(dl, fma(c2, SIMD[f32, 8](-8.0), t2), tot)
    comptime for i in range(8):
        red[wave * 256 + acc_row(0, i, half) * 16 + h] = tot[i]
    barrier()
    if tid < 256:
        var col = tid // 16
        var r = tid % 16
        if col < M:
            var s = Float32(0)
            comptime for w in range(FW_WAVES):
                s += rebind[Float32](red[w * 256 + col * 16 + r])
            Cp[0, col, Int(block_idx.x) * 16 + r] = rebind[Cp.ElementType](s)
