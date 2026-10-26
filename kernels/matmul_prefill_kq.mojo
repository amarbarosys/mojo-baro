from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu import block_idx, thread_idx, WARP_SIZE
from std.math import ceildiv, fma
from std.utils import StaticTuple
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from layout.tensor_core import mma

from gemv_kq import kq_lane16, kq_bytes, GT_Q4K
from matmul_prefill_lds import lds_chunk, LDS_WAVES, LDS_THREADS
from q4x_kernels import KS16, UP

comptime f32 = DType.float32
comptime f16 = DType.float16
comptime bf16 = DType.bfloat16


@always_inline
def kq_step_s[GT: Int](j: Int) -> Tuple[Int, Int]:
    comptime if GT == GT_Q4K:
        var s = 4 * (j // 2) + 2 * (j % 2)
        return (s, s + 1)
    else:
        var s = (j // 4) * 8 + (j % 2) * 2 + (j % 4) // 2
        return (s, s + 4)


@always_inline
def kq_step_k[GT: Int](j: Int) -> Tuple[Int, Int]:
    comptime if GT == GT_Q4K:
        var lo = (j // 2) * 64 + (j % 2) * 16
        return (lo, lo + 32)
    else:
        var lo = (j // 4) * 128 + (j % 2) * 32 + ((j % 4) // 2) * 16
        return (lo, lo + 64)


@always_inline
def kq_f16(r: KS16) -> SIMD[f16, 16]:
    return fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2])).cast[f16]()


@__llvm_metadata(`rocdl.flat_work_group_size`=StaticTuple[Int32, 1](Int32(LDS_THREADS)))
def amar_matmul_prefill_kq[
    GT: Int, WM: Int, WN: Int, TM: Int, TN: Int, ACC: Bool,
    ALayout: TensorLayout, CLayout: TensorLayout
](
    A: TileTensor[bf16, ALayout, MutAnyOrigin],
    w: UP,
    C: TileTensor[f32, CLayout, MutAnyOrigin],
    m: Int32,
    n: Int32,
    k_dim: Int32,
):
    comptime assert A.flat_rank == 2 and C.flat_rank == 2
    comptime assert WM * WN == LDS_WAVES
    comptime NT = LDS_THREADS
    comptime BM = WM * TM * 16
    comptime BN = WN * TN * 16
    comptime A_CHUNKS = BM * 4
    comptime A_PER = ceildiv(A_CHUNKS, NT)
    comptime assert BN <= NT and BM <= NT and BM % 8 == 0
    comptime SBB = kq_bytes[GT]()

    var M = Int(m)
    var N = Int(n)
    var K = Int(k_dim)
    var tid = Int(thread_idx.x)
    var wave = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var h = lane % 16
    var half = lane // 16
    var wm = wave // WN
    var wn = wave % WN
    var block_row = Int(block_idx.y) * BM
    var block_col = Int(block_idx.x) * BN
    if block_row >= M or block_col >= N:
        return
    var row0 = block_row + wm * TM * 16
    var col0 = block_col + wn * TN * 16

    var sa = stack_allocation[f16, address_space=AddressSpace.SHARED](row_major[2 * BM, 32]())
    var sb = stack_allocation[f16, address_space=AddressSpace.SHARED](row_major[2 * BN, 32]())
    var sav = sa.vectorize[1, 8]()
    var sbv = sb.vectorize[1, 8]()
    var Av = A.vectorize[1, 8]()

    var acc = Array[SIMD[f32, 8], TM * TN](fill=SIMD[f32, 8](0))
    var sta = Array[SIMD[bf16, 8], A_PER](fill=SIMD[bf16, 8](0))
    var rlo: KS16 = (SIMD[DType.int8, 16](0), Scalar[f32](0), Scalar[f32](0), 0)
    var rhi: KS16 = (SIMD[DType.int8, 16](0), Scalar[f32](0), Scalar[f32](0), 0)
    var nb = K // 32
    var rowb = (K // 256) * SBB

    var b_ok = tid < BN
    var wb = min(block_col + tid, N - 1) * rowb

    for step in range(nb + 1):
        barrier()
        if step < nb:
            var j = step % 8
            var kk = kq_step_k[GT](j)
            var kbase = (step // 8) * 256
            comptime for s in range(A_PER):
                var v = tid + s * NT
                var r = v // 4
                var c = v % 4
                var gr = block_row + r
                if (A_CHUNKS % NT == 0 or v < A_CHUNKS) and gr < M:
                    var kc = kbase + (kk[0] if c < 2 else kk[1]) + (c % 2) * 8
                    sta[s] = rebind[SIMD[bf16, 8]](Av[gr, kc // 8])
                else:
                    sta[s] = SIMD[bf16, 8](0)
            if b_ok:
                var ss = kq_step_s[GT](j)
                var base = wb + (step // 8) * SBB
                rlo = kq_lane16[GT](w, base, ss[0])
                rhi = kq_lane16[GT](w, base, ss[1])

        if step > 0:
            var cur = (step - 1) % 2
            var afr = Array[SIMD[f16, 16], TM * 2](uninitialized=True)
            comptime for tm in range(TM):
                var ar = wm * TM * 16 + tm * 16 + h
                var arow = cur * BM + ar
                var a0 = rebind[SIMD[f16, 8]](sav[arow, lds_chunk(ar, 0)])
                var a1 = rebind[SIMD[f16, 8]](sav[arow, lds_chunk(ar, 1)])
                var a2 = rebind[SIMD[f16, 8]](sav[arow, lds_chunk(ar, 2)])
                var a3 = rebind[SIMD[f16, 8]](sav[arow, lds_chunk(ar, 3)])
                afr[2 * tm] = a0.join(a1)
                afr[2 * tm + 1] = a2.join(a3)
            comptime for tn in range(TN):
                var bc = wn * TN * 16 + tn * 16 + h
                var brow = cur * BN + bc
                var b0 = rebind[SIMD[f16, 8]](sbv[brow, lds_chunk(bc, 0)])
                var b1 = rebind[SIMD[f16, 8]](sbv[brow, lds_chunk(bc, 1)])
                var b2 = rebind[SIMD[f16, 8]](sbv[brow, lds_chunk(bc, 2)])
                var b3 = rebind[SIMD[f16, 8]](sbv[brow, lds_chunk(bc, 3)])
                var blo = b0.join(b1)
                var bhi = b2.join(b3)
                comptime for tm in range(TM):
                    var t = SIMD[f32, 8](0)
                    mma(t, afr[2 * tm], blo, acc[tm * TN + tn])
                    var t2 = SIMD[f32, 8](0)
                    mma(t2, afr[2 * tm + 1], bhi, t)
                    acc[tm * TN + tn] = t2

        if step < nb:
            var buf = step % 2
            comptime for s in range(A_PER):
                var v = tid + s * NT
                var r = v // 4
                var c = v % 4
                if A_CHUNKS % NT == 0 or v < A_CHUNKS:
                    sav[buf * BM + r, lds_chunk(r, c)] = rebind[sav.ElementType](sta[s].cast[f16]())
            if b_ok:
                var brow = buf * BN + tid
                var vlo = kq_f16(rlo)
                var vhi = kq_f16(rhi)
                sbv[brow, lds_chunk(tid, 0)] = rebind[sbv.ElementType](vlo.slice[8, offset=0]())
                sbv[brow, lds_chunk(tid, 1)] = rebind[sbv.ElementType](vlo.slice[8, offset=8]())
                sbv[brow, lds_chunk(tid, 2)] = rebind[sbv.ElementType](vhi.slice[8, offset=0]())
                sbv[brow, lds_chunk(tid, 3)] = rebind[sbv.ElementType](vhi.slice[8, offset=8]())

    comptime for tm in range(TM):
        comptime for tn in range(TN):
            var c = col0 + tn * 16 + h
            if c < N:
                comptime for i in range(8):
                    var r = row0 + tm * 16 + 2 * i + half
                    if r < M:
                        comptime if ACC:
                            C[r, c] = rebind[C.ElementType](
                                rebind[Scalar[f32]](C[r, c]) + acc[tm * TN + tn][i]
                            )
                        else:
                            C[r, c] = rebind[C.ElementType](acc[tm * TN + tn][i])
