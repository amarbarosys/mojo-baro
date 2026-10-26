from std.math import fma, tanh
from bexp import exp
from max.gpu import block_idx, lane_id, thread_idx, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from matmul_skinny import ROW_WAVES
from q4x_kernels import KS16, q4k_s16, q6k_s16, UP
from moe import Q4K_BYTES, Q6K_BYTES

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime GT_Q4K = 12
comptime GT_Q6K = 14


@always_inline
def kq_bytes[GT: Int]() -> Int:
    comptime assert GT == GT_Q4K or GT == GT_Q6K
    return Q4K_BYTES if GT == GT_Q4K else Q6K_BYTES


@always_inline
def kq_lane16[GT: Int](w: UP, base: Int, s: Int) -> KS16:
    comptime if GT == GT_Q4K:
        return q4k_s16(w, base, s)
    else:
        return q6k_s16(w, base, s)


@always_inline
def kq_lane_part[GT: Int, ADT: DType, XL: TensorLayout](X: TileTensor[ADT, XL, MutAnyOrigin], w: UP, rb: Int, k: Int, lane: Int) -> SIMD[f32, 16]:
    comptime assert X.flat_rank == 2
    var Xv = X.vectorize[1, 16]()
    var s = lane % 16
    var b = lane // 16
    var acc = SIMD[f32, 16](0)
    while b < k // 256:
        var r = kq_lane16[GT](w, rb + b * kq_bytes[GT](), s)
        var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
        var x = rebind[SIMD[ADT, 16]](Xv[0, (b * 256 + r[3]) // 16]).cast[f32]()
        acc = fma(v, x, acc)
        b += 2
    return acc


@always_inline
def kq_lane_part_s[GT: Int, S: Int, ADT: DType, XL: TensorLayout](X: TileTensor[ADT, XL, MutAnyOrigin], w: UP, rb: Int, k: Int, wave: Int, lane: Int) -> SIMD[f32, 16]:
    """kq_lane_part over every S-th superblock pair, starting at this wave's share (split-K)."""
    comptime assert X.flat_rank == 2
    var Xv = X.vectorize[1, 16]()
    var acc = SIMD[f32, 16](0)
    var b = (wave % S) * 2 + lane // 16
    while b < k // 256:
        var r = kq_lane16[GT](w, rb + b * kq_bytes[GT](), lane % 16)
        var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
        acc = fma(v, rebind[SIMD[ADT, 16]](Xv[0, (b * 256 + r[3]) // 16]).cast[f32](), acc)
        b += 2 * S
    return acc


@always_inline
def kq_tree16(acc: SIMD[f32, 16]) -> Float32:
    var a = acc
    comptime for i in range(4):
        comptime for j in range(8 >> i):
            a[j] = a[j] + a[j + (8 >> i)]
    return a[0]


@always_inline
def kq_wave_sum(v0: Float32) -> Float32:
    var v = v0
    comptime for i in range(5):
        v += warp.shuffle_xor(v, UInt32(1 << i))
    return v


@always_inline
def gemv_epi[EPI: Int, CLayout: TensorLayout, BLayout: TensorLayout, ODT: DType = bf16](
    C: TileTensor[f32, CLayout, MutAnyOrigin], Ob: TileTensor[ODT, BLayout, MutAnyOrigin], row: Int, total: Float32
):
    comptime assert C.flat_rank == 1 and Ob.flat_rank == 1
    comptime if EPI == 0:
        C[row] = rebind[C.ElementType](total)
    elif EPI == 1:
        C[row] = rebind[C.ElementType](rebind[Scalar[f32]](C[row]) + total)
    elif EPI == 2:
        var g = rebind[Scalar[f32]](C[row])
        var gelu = 0.5 * g * (1 + tanh(0.7978845608028654 * g * (1 + 0.044715 * g * g)))
        Ob[row] = rebind[Ob.ElementType]((gelu * total).cast[ODT]())
    else:
        var g = rebind[Scalar[f32]](C[row])
        var silu = g / (1 + exp(-g))
        Ob[row] = rebind[Ob.ElementType]((silu * total).cast[ODT]())


def amar_gemv_kq[
    GTA: Int, GTB: Int, EPI: Int, ALayout: TensorLayout, CLayout: TensorLayout, BLayout: TensorLayout, ADT: DType = bf16
](
    A: TileTensor[ADT, ALayout, MutAnyOrigin],
    W: UP,
    C: TileTensor[f32, CLayout, MutAnyOrigin],
    Ob: TileTensor[ADT, BLayout, MutAnyOrigin],
    n: Int32,
    k_dim: Int32,
    split: Int32,
    offb: Int32,
):
    var K = Int(k_dim)
    var lane = Int(lane_id())
    var row = Int(block_idx.x) * ROW_WAVES + Int(thread_idx.x) // WARP_SIZE
    if row >= Int(n):
        return
    var acc: SIMD[f32, 16]
    if row < Int(split):
        acc = kq_lane_part[GTA, ADT](A, W, row * (K // 256) * kq_bytes[GTA](), K, lane)
    else:
        acc = kq_lane_part[GTB, ADT](A, W, Int(offb) + (row - Int(split)) * (K // 256) * kq_bytes[GTB](), K, lane)
    var total = kq_wave_sum(kq_tree16(acc))
    if lane == 0:
        gemv_epi[EPI, ODT=ADT](C, Ob, row, total)


def amar_gemv_kq_gateup[
    GT: Int, GELU: Bool, ALayout: TensorLayout, BLayout: TensorLayout, ADT: DType = bf16
](A: TileTensor[ADT, ALayout, MutAnyOrigin], WG: UP, WU: UP, Ob: TileTensor[ADT, BLayout, MutAnyOrigin], n: Int32, k_dim: Int32):
    """FFN gate and up in one launch (wavegroup's gateup): Ob = act(gate . a) * (up . a), one wave per row, one read of a."""
    comptime assert Ob.flat_rank == 1
    var K = Int(k_dim)
    var lane = Int(lane_id())
    var row = Int(block_idx.x) * ROW_WAVES + Int(thread_idx.x) // WARP_SIZE
    if row >= Int(n):
        return
    var rb = row * (K // 256) * kq_bytes[GT]()
    var g = kq_wave_sum(kq_tree16(kq_lane_part[GT, ADT](A, WG, rb, K, lane)))
    var u = kq_wave_sum(kq_tree16(kq_lane_part[GT, ADT](A, WU, rb, K, lane)))
    if lane == 0:
        var a: Float32
        comptime if GELU:
            a = 0.5 * g * (1 + tanh(0.7978845608028654 * g * (1 + 0.044715 * g * g)))
        else:
            a = g / (1 + exp(-g))
        Ob[row] = rebind[Ob.ElementType]((a * u).cast[ADT]())



def amar_gemv_kq_splitk[
    GTA: Int, GTB: Int, S: Int, EPI: Int, ALayout: TensorLayout, CLayout: TensorLayout, BLayout: TensorLayout, ADT: DType = bf16
](
    A: TileTensor[ADT, ALayout, MutAnyOrigin], W: UP, C: TileTensor[f32, CLayout, MutAnyOrigin], Ob: TileTensor[ADT, BLayout, MutAnyOrigin],
    n: Int32, k_dim: Int32, split: Int32, offb: Int32,
):
    """amar_gemv_kq with S waves per row (wavegroup's gemv_split): more blocks for narrow outputs such as QKV.
    Block = ROW_WAVES waves = ROW_WAVES/S rows; partials meet in LDS in wave order, so the sum is deterministic."""
    comptime assert ROW_WAVES % S == 0
    var K = Int(k_dim)
    var wave = Int(thread_idx.x) // WARP_SIZE
    var lane = Int(lane_id())
    var row = Int(block_idx.x) * (ROW_WAVES // S) + wave // S
    var acc = SIMD[f32, 16](0)
    if row < Int(split):
        acc = kq_lane_part_s[GTA, S, ADT](A, W, row * (K // 256) * kq_bytes[GTA](), K, wave, lane)
    elif row < Int(n):
        acc = kq_lane_part_s[GTB, S, ADT](A, W, Int(offb) + (row - Int(split)) * (K // 256) * kq_bytes[GTB](), K, wave, lane)
    var part = stack_allocation[f32, address_space=AddressSpace.SHARED](row_major[ROW_WAVES]())
    var total = kq_wave_sum(kq_tree16(acc))
    if lane == 0:
        part[wave] = rebind[part.ElementType](total)
    barrier()
    if wave % S == 0 and lane == 0 and row < Int(n):
        var sum: Float32 = 0
        comptime for i in range(S):
            sum += rebind[Scalar[f32]](part[wave + i])
        gemv_epi[EPI, ODT=ADT](C, Ob, row, sum)
