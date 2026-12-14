from arch import perm, sdot4, sudot4
from max.gpu import block_idx, global_idx, lane_id, thread_idx, WARP_SIZE
from max.gpu.primitives import warp
from std.memory import bitcast
from std.builtin.globals import global_constant
from std.bit import pop_count
from std.sys import get_defined_int
from std.math import fma
from bexp import exp
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout

comptime Q4X_GEMM_SPLIT_LOADS = get_defined_int["Q4X_GEMM_SPLIT_LOADS", 0]() != 0
comptime Q4X_GEMM_QB_PREFETCH = get_defined_int["Q4X_GEMM_QB_PREFETCH", 0]() != 0
comptime Q4X_GEMM_PIPE2 = get_defined_int["Q4X_GEMM_PIPE2", 0]() != 0
comptime Q4X_GEMM_PIPE3 = get_defined_int["Q4X_GEMM_PIPE3", 0]() != 0
comptime Q4X_GEMM_COALESCED = get_defined_int["Q4X_GEMM_COALESCED", 0]() != 0

comptime f32 = DType.float32
comptime f16 = DType.float16
comptime bf16 = DType.bfloat16
comptime i32 = DType.int32
comptime u8 = DType.uint8
comptime u16 = DType.uint16
comptime i8 = DType.int8

comptime N_EXP = get_defined_int["BARO_N_EXP", 256]()
comptime TOPK = get_defined_int["BARO_TOPK", 8]()
comptime E_FFN = get_defined_int["BARO_E_FFN", 512]()
comptime SH_FFN = get_defined_int["BARO_SH_FFN", 512]()
comptime MOE_H = get_defined_int["BARO_H", 2048]()

comptime MOE_WAVES = 8
comptime MOE_THREADS = MOE_WAVES * WARP_SIZE
comptime MOE_VEC = 8

comptime Q4K = 256
comptime Q4K_BYTES = 144
comptime Q6K = 256
comptime Q6K_BYTES = 210


@always_inline
def q4k_scale_min(
    w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, j: Int
) -> Tuple[Int, Int]:
    var d = Int(w[unsafe_offset=base + 4 + j % 4])
    var m = Int(w[unsafe_offset=base + 8 + j % 4])
    if j < 4:
        return (d & 0x3F, m & 0x3F)
    var md = Int(w[unsafe_offset=base + 12 + j - 4])
    return ((md & 0x0F) | ((d >> 2) & 0x30), (md >> 4) | ((m >> 2) & 0x30))


@always_inline
def q4k_value(
    w: MutPointer[Scalar[u8], MutAnyOrigin], row_base: Int, k: Int
) -> Scalar[f32]:
    var block = k // Q4K
    var within = k % Q4K
    var group = within // 32
    var in_group = within % 32
    var base = row_base + block * Q4K_BYTES
    var dbits = Int(w[unsafe_offset=base]) | (Int(w[unsafe_offset=base + 1]) << 8)
    var mbits = Int(w[unsafe_offset=base + 2]) | (Int(w[unsafe_offset=base + 3]) << 8)
    var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(dbits)))[0].cast[f32]()
    var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(mbits)))[0].cast[f32]()
    var sc, mn = q4k_scale_min(w, base, group)
    var qbyte = Int(w[unsafe_offset=base + 16 + (group // 2) * 32 + in_group])
    var q = qbyte & 0x0F if group % 2 == 0 else qbyte >> 4
    return (d * Scalar[f32](sc * q) - dm * Scalar[f32](mn)).cast[bf16]().cast[f32]()


def amar_moe_router_top8[
    LLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout
](
    L: TileTensor[f32, LLayout, MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    W: TileTensor[f32, WLayout, MutAnyOrigin],
):
    comptime assert L.flat_rank == 1 and IDX.flat_rank == 1 and W.flat_rank == 1
    comptime PER = N_EXP // WARP_SIZE
    var lane = Int(lane_id())
    var v = Array[Scalar[f32], PER](uninitialized=True)
    var lm = Scalar[f32](-3.4028234663852886e38)
    comptime for m in range(PER):
        v[m] = rebind[Scalar[f32]](L[lane + m * WARP_SIZE])
        if v[m] > lm:
            lm = v[m]
    var mx = warp.max(lm)
    var ls = Scalar[f32](0)
    comptime for m in range(PER):
        v[m] = exp(v[m] - mx)
        ls += v[m]
    var tot = warp.sum(ls)
    comptime for m in range(PER):
        v[m] = v[m] / tot
    var wsum = Scalar[f32](0)
    for j in range(TOPK):
        var best = Scalar[f32](-1)
        var bi = N_EXP
        comptime for m in range(PER):
            if v[m] > best:
                best = v[m]
                bi = lane + m * WARP_SIZE
        var gbest = warp.max(best)
        var cand = bi if best == gbest else N_EXP
        var gi = -warp.max(-cand)
        if gi == bi and best == gbest:
            comptime for m in range(PER):
                if lane + m * WARP_SIZE == gi:
                    v[m] = Scalar[f32](-1)
        if lane == 0:
            IDX[j] = rebind[IDX.ElementType](Int32(gi))
            W[j] = rebind[W.ElementType](gbest)
        wsum += gbest
    if lane == 0:
        for j in range(TOPK):
            W[j] = rebind[W.ElementType](rebind[Scalar[f32]](W[j]) / wsum)


def amar_moe_router_top1[
    LLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout
](
    L: TileTensor[f32, LLayout, MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    W: TileTensor[f32, WLayout, MutAnyOrigin],
):
    comptime assert L.flat_rank == 1 and IDX.flat_rank == 1 and W.flat_rank == 1
    comptime PER = N_EXP // WARP_SIZE
    var lane = Int(lane_id())
    var v = Array[Scalar[f32], PER](uninitialized=True)
    var lm = Scalar[f32](-3.4028234663852886e38)
    comptime for m in range(PER):
        v[m] = rebind[Scalar[f32]](L[lane + m * WARP_SIZE])
        if v[m] > lm:
            lm = v[m]
    var mx = warp.max(lm)
    var ls = Scalar[f32](0)
    comptime for m in range(PER):
        v[m] = exp(v[m] - mx)
        ls += v[m]
    var tot = warp.sum(ls)
    var best = Scalar[f32](-1)
    var bi = N_EXP
    comptime for m in range(PER):
        v[m] = v[m] / tot
        if v[m] > best:
            best = v[m]
            bi = lane + m * WARP_SIZE
    var gbest = warp.max(best)
    var cand = bi if best == gbest else N_EXP
    var gi = -warp.max(-cand)
    if lane == 0:
        IDX[0] = rebind[IDX.ElementType](Int32(gi))
        W[0] = rebind[W.ElementType](Scalar[f32](1.0))


@always_inline
def router_top8_sig_body[
    LLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    XLayout: TensorLayout, GLayout: TensorLayout, OLayout: TensorLayout
](
    L: TileTensor[f32, LLayout, MutAnyOrigin],
    mut IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    mut W: TileTensor[f32, WLayout, MutAnyOrigin],
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    G: TileTensor[f32, GLayout, MutAnyOrigin],
    mut O: TileTensor[f32, OLayout, MutAnyOrigin],
    K: Int,
):
    comptime assert L.flat_rank == 1 and IDX.flat_rank == 1 and W.flat_rank == 1
    comptime assert X.flat_rank == 1 and G.flat_rank == 1 and O.flat_rank == 1
    comptime PER = N_EXP // WARP_SIZE
    var lane = Int(lane_id())
    var v = Array[Scalar[f32], PER](uninitialized=True)
    var lm = Scalar[f32](-3.4028234663852886e38)
    comptime for m in range(PER):
        v[m] = rebind[Scalar[f32]](L[lane + m * WARP_SIZE])
        if v[m] > lm:
            lm = v[m]
    var mx = warp.max(lm)
    var ls = Scalar[f32](0)
    comptime for m in range(PER):
        v[m] = exp(v[m] - mx)
        ls += v[m]
    var tot = warp.sum(ls)
    comptime for m in range(PER):
        v[m] = v[m] / tot
    var wsum = Scalar[f32](0)
    for j in range(TOPK):
        var best = Scalar[f32](-1)
        var bi = N_EXP
        comptime for m in range(PER):
            if v[m] > best:
                best = v[m]
                bi = lane + m * WARP_SIZE
        var gbest = warp.max(best)
        var cand = bi if best == gbest else N_EXP
        var gi = -warp.max(-cand)
        if gi == bi and best == gbest:
            comptime for m in range(PER):
                if lane + m * WARP_SIZE == gi:
                    v[m] = Scalar[f32](-1)
        if lane == 0:
            IDX[j] = rebind[IDX.ElementType](Int32(gi))
            W[j] = rebind[W.ElementType](gbest)
        wsum += gbest
    if lane == 0:
        for j in range(TOPK):
            W[j] = rebind[W.ElementType](rebind[Scalar[f32]](W[j]) / wsum)
    var Xv = X.vectorize[8]()
    var Gv = G.vectorize[8]()
    var acc = SIMD[f32, 8](0)
    var i = lane
    while i < K // 8:
        acc = fma(rebind[SIMD[f32, 8]](Xv[i]), rebind[SIMD[f32, 8]](Gv[i]), acc)
        i += WARP_SIZE
    var t = warp.sum(acc.reduce_add())
    if lane == 0:
        O[0] = rebind[O.ElementType](Scalar[f32](1) / (Scalar[f32](1) + exp(-t)))


def amar_moe_router_top8_sig[
    LLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    XLayout: TensorLayout, GLayout: TensorLayout, OLayout: TensorLayout
](
    L: TileTensor[f32, LLayout, MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    W: TileTensor[f32, WLayout, MutAnyOrigin],
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    G: TileTensor[f32, GLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    k_dim: Int32,
):
    var IDX_ = IDX
    var W_ = W
    var O_ = O
    router_top8_sig_body(L, IDX_, W_, X, G, O_, Int(k_dim))


def amar_moe_sig_gate[
    XLayout: TensorLayout, GLayout: TensorLayout, OLayout: TensorLayout
](
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    G: TileTensor[f32, GLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    k_dim: Int32,
):
    comptime assert X.flat_rank == 1 and G.flat_rank == 1 and O.flat_rank == 1

    var lane = Int(lane_id())
    var K = Int(k_dim)
    var Xv = X.vectorize[8]()
    var Gv = G.vectorize[8]()
    var acc = SIMD[f32, 8](0)
    var i = lane
    while i < K // 8:
        acc = fma(rebind[SIMD[f32, 8]](Xv[i]), rebind[SIMD[f32, 8]](Gv[i]), acc)
        i += WARP_SIZE
    var t = warp.sum(acc.reduce_add())
    if lane == 0:
        O[0] = rebind[O.ElementType](Scalar[f32](1) / (Scalar[f32](1) + exp(-t)))


def amar_moe_gate_up[
    NSEL: Int, FFN: Int,
    XLayout: TensorLayout, GLayout: TensorLayout, ULayout: TensorLayout,
    ILayout: TensorLayout, HLayout: TensorLayout
](
    Xb: TileTensor[bf16, XLayout, MutAnyOrigin],
    WG: TileTensor[bf16, GLayout, MutAnyOrigin],
    WU: TileTensor[bf16, ULayout, MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HO: TileTensor[f32, HLayout, MutAnyOrigin],
    k_dim: Int32,
):
    comptime assert Xb.flat_rank == 2 and WG.flat_rank == 2 and WU.flat_rank == 2
    comptime assert IDX.flat_rank == 1 and HO.flat_rank == 1

    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return

    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row = e * FFN + r
    var lane = Int(lane_id())
    var K = Int(k_dim)

    var Xv = Xb.vectorize[1, MOE_VEC]()
    var Gv = WG.vectorize[1, MOE_VEC]()
    var Uv = WU.vectorize[1, MOE_VEC]()
    comptime STEP = WARP_SIZE * MOE_VEC

    var ag = SIMD[f32, MOE_VEC](0)
    var au = SIMD[f32, MOE_VEC](0)
    var kk = 0
    while kk < K:
        var a = rebind[SIMD[bf16, MOE_VEC]](
            Xv[0, kk // MOE_VEC + lane]
        ).cast[f32]()
        ag += rebind[SIMD[bf16, MOE_VEC]](
            Gv[row, kk // MOE_VEC + lane]
        ).cast[f32]() * a
        au += rebind[SIMD[bf16, MOE_VEC]](
            Uv[row, kk // MOE_VEC + lane]
        ).cast[f32]() * a
        kk += STEP

    var g = warp.sum(ag.reduce_add())
    var u = warp.sum(au.reduce_add())
    if lane == 0:
        HO[wid] = rebind[HO.ElementType](
            g / (Scalar[f32](1) + exp(-g)) * u
        )


def amar_moe_down[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, DLayout: TensorLayout, ILayout: TensorLayout,
    WLayout: TensorLayout, OLayout: TensorLayout
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: TileTensor[bf16, DLayout, MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
):
    comptime assert Hb.flat_rank == 2 and WD.flat_rank == 2
    comptime assert IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1

    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var N = Int(n)
    if c >= N:
        return

    var lane = Int(lane_id())
    var Hv = Hb.vectorize[1, MOE_VEC]()
    var Dv = WD.vectorize[1, MOE_VEC]()
    comptime STEP = WARP_SIZE * MOE_VEC

    var out = Scalar[f32](0)
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row = e * N + c
        var acc = SIMD[f32, MOE_VEC](0)
        var kk = 0
        while kk < FFN:
            var h = rebind[SIMD[bf16, MOE_VEC]](
                Hv[j, kk // MOE_VEC + lane]
            ).cast[f32]()
            acc += rebind[SIMD[bf16, MOE_VEC]](
                Dv[row, kk // MOE_VEC + lane]
            ).cast[f32]() * h
            kk += STEP
        out += rebind[Scalar[f32]](WT[j]) * warp.sum(acc.reduce_add())

    if lane == 0:
        O[c] = rebind[O.ElementType](out)


@always_inline
def q4k_row_dot[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var acc = Scalar[f32](0)
    var k = lane
    while k < k_dim:
        acc += rebind[Scalar[bf16]](X[x_row, k]).cast[f32]() * q4k_value(W, row_base, k)
        k += WARP_SIZE
    return warp.sum(acc)


@always_inline
def q4k_dot_blocks[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // Q4K
    var acc = SIMD[f32, 16](0)
    var b = lane // 8
    var s = lane % 8
    var pair = s // 2
    var half = (s % 2) * 16
    comptime assert not (Q4X_GEMM_COALESCED and (Q4X_GEMM_PIPE2 or Q4X_GEMM_PIPE3)), "q4x: coalesced repack is incompatible with pipe2/pipe3 gemm"
    comptime if Q4X_GEMM_COALESCED and not Q4X_GEMM_PIPE2 and not Q4X_GEMM_PIPE3:
        while b < nb:
            var gbase = row_base + (b // 4) * 4 * Q4K_BYTES
            var gi = b % 4
            var hdr = W.unsafe_offset(gbase + gi * 16).load[width=16]()
            var qb = W.unsafe_offset(gbase + 64 + gi * 128 + pair * 32 + half).load[width=16]()
            var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[0]) | (Int(hdr[1]) << 8))))[0].cast[f32]()
            var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[2]) | (Int(hdr[3]) << 8))))[0].cast[f32]()
            var hw = bitcast[DType.uint32, 4](hdr)
            var g0 = 2 * pair
            var g1 = g0 + 1
            var p0 = q4k_sm_w(hw, g0)
            var p1 = q4k_sm_w(hw, g1)
            var lo = (qb & 0x0F).cast[f32]()
            var hi = (qb >> 4).cast[f32]()
            var v0 = (SIMD[f32, 16](d * Scalar[f32](p0[0])) * lo - SIMD[f32, 16](dm * Scalar[f32](p0[1]))).cast[bf16]().cast[f32]()
            var v1 = (SIMD[f32, 16](d * Scalar[f32](p1[0])) * hi - SIMD[f32, 16](dm * Scalar[f32](p1[1]))).cast[bf16]().cast[f32]()
            var k0 = b * Q4K + g0 * 32 + half
            var a0 = rebind[SIMD[bf16, 16]](Xv[x_row, k0 // 16]).cast[f32]()
            var a1 = rebind[SIMD[bf16, 16]](Xv[x_row, (k0 + 32) // 16]).cast[f32]()
            acc = fma(v0, a0, fma(v1, a1, acc))
            b += 4
    elif Q4X_GEMM_QB_PREFETCH:
        while b < nb:
            var base = row_base + b * Q4K_BYTES
            var qb = W.unsafe_offset(base + 16 + pair * 32 + half).load[width=16]()
            var hdr = W.unsafe_offset(base).load[width=16]()
            var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[0]) | (Int(hdr[1]) << 8))))[0].cast[f32]()
            var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[2]) | (Int(hdr[3]) << 8))))[0].cast[f32]()
            var g0 = 2 * pair
            var g1 = g0 + 1
            var hw = bitcast[DType.uint32, 4](hdr)
            var p0 = q4k_sm_w(hw, g0)
            var p1 = q4k_sm_w(hw, g1)
            var sc0 = p0[0]
            var mn0 = p0[1]
            var sc1 = p1[0]
            var mn1 = p1[1]
            var lo = (qb & 0x0F).cast[f32]()
            var hi = (qb >> 4).cast[f32]()
            var v0 = (SIMD[f32, 16](d * Scalar[f32](sc0)) * lo - SIMD[f32, 16](dm * Scalar[f32](mn0))).cast[bf16]().cast[f32]()
            var v1 = (SIMD[f32, 16](d * Scalar[f32](sc1)) * hi - SIMD[f32, 16](dm * Scalar[f32](mn1))).cast[bf16]().cast[f32]()
            var k0 = b * Q4K + g0 * 32 + half
            var a0 = rebind[SIMD[bf16, 16]](Xv[x_row, k0 // 16]).cast[f32]()
            var a1 = rebind[SIMD[bf16, 16]](Xv[x_row, (k0 + 32) // 16]).cast[f32]()
            acc = fma(v0, a0, fma(v1, a1, acc))
            b += 4
    else:
        while b < nb:
            var base = row_base + b * Q4K_BYTES
            var hdr = W.unsafe_offset(base).load[width=16]()
            var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[0]) | (Int(hdr[1]) << 8))))[0].cast[f32]()
            var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[2]) | (Int(hdr[3]) << 8))))[0].cast[f32]()
            var g0 = 2 * pair
            var g1 = g0 + 1
            var hw = bitcast[DType.uint32, 4](hdr)
            var p0 = q4k_sm_w(hw, g0)
            var p1 = q4k_sm_w(hw, g1)
            var sc0 = p0[0]
            var mn0 = p0[1]
            var sc1 = p1[0]
            var mn1 = p1[1]
            var qb = W.unsafe_offset(base + 16 + pair * 32 + half).load[width=16]()
            var lo = (qb & 0x0F).cast[f32]()
            var hi = (qb >> 4).cast[f32]()
            var v0 = (SIMD[f32, 16](d * Scalar[f32](sc0)) * lo - SIMD[f32, 16](dm * Scalar[f32](mn0))).cast[bf16]().cast[f32]()
            var v1 = (SIMD[f32, 16](d * Scalar[f32](sc1)) * hi - SIMD[f32, 16](dm * Scalar[f32](mn1))).cast[bf16]().cast[f32]()
            var k0 = b * Q4K + g0 * 32 + half
            var a0 = rebind[SIMD[bf16, 16]](Xv[x_row, k0 // 16]).cast[f32]()
            var a1 = rebind[SIMD[bf16, 16]](Xv[x_row, (k0 + 32) // 16]).cast[f32]()
            acc = fma(v0, a0, fma(v1, a1, acc))
            b += 4
    return warp.sum(acc.reduce_add())


@always_inline
def q4k_dot_blocks_fill[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    F: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    fill_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // Q4K
    var acc = SIMD[f32, 16](0)
    var b = lane // 8
    var s = lane % 8
    var pair = s // 2
    var half = (s % 2) * 16
    while b < nb:
        var base = row_base + b * Q4K_BYTES
        var hdr = W.unsafe_offset(base).load[width=16]()
        var fbase = fill_base + b * Q4K_BYTES
        if s == 0:
            F.unsafe_offset(fbase).store(hdr)
        var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[0]) | (Int(hdr[1]) << 8))))[0].cast[f32]()
        var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[2]) | (Int(hdr[3]) << 8))))[0].cast[f32]()
        var g0 = 2 * pair
        var g1 = g0 + 1
        var hw = bitcast[DType.uint32, 4](hdr)
        var p0 = q4k_sm_w(hw, g0)
        var p1 = q4k_sm_w(hw, g1)
        var sc0 = p0[0]
        var mn0 = p0[1]
        var sc1 = p1[0]
        var mn1 = p1[1]
        var qb = W.unsafe_offset(base + 16 + pair * 32 + half).load[width=16]()
        F.unsafe_offset(fbase + 16 + pair * 32 + half).store(qb)
        var lo = (qb & 0x0F).cast[f32]()
        var hi = (qb >> 4).cast[f32]()
        var v0 = (SIMD[f32, 16](d * Scalar[f32](sc0)) * lo - SIMD[f32, 16](dm * Scalar[f32](mn0))).cast[bf16]().cast[f32]()
        var v1 = (SIMD[f32, 16](d * Scalar[f32](sc1)) * hi - SIMD[f32, 16](dm * Scalar[f32](mn1))).cast[bf16]().cast[f32]()
        var k0 = b * Q4K + g0 * 32 + half
        var a0 = rebind[SIMD[bf16, 16]](Xv[x_row, k0 // 16]).cast[f32]()
        var a1 = rebind[SIMD[bf16, 16]](Xv[x_row, (k0 + 32) // 16]).cast[f32]()
        acc = fma(v0, a0, fma(v1, a1, acc))
        b += 4
    return warp.sum(acc.reduce_add())


def q4k_decode_vector[
    OLayout: TensorLayout,
](
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
):
    comptime assert O.flat_rank == 1
    var k = global_idx.x
    if k < Q4K:
        O[k] = rebind[O.ElementType](q4k_value(W, 0, k))


@always_inline
def q6k_value(
    w: MutPointer[Scalar[u8], MutAnyOrigin], row_base: Int, k: Int
) -> Scalar[f32]:
    var block = k // Q6K
    var within = k % Q6K
    var half = within // 128
    var group = (within % 128) // 32
    var lane = within % 32
    var base = row_base + block * Q6K_BYTES
    var ql_index = lane if group == 0 or group == 2 else lane + 32
    var ql = Int(w[unsafe_offset=base + half * 64 + ql_index])
    var qh = Int(w[unsafe_offset=base + 128 + half * 32 + lane])
    var shift = 0 if group == 0 else 2 if group == 1 else 4 if group == 2 else 6
    var q = ((ql >> (0 if group < 2 else 4)) & 0x0F) | (((qh >> shift) & 0x03) << 4)
    var scale_index = half * 8 + (lane // 16) + group * 2
    var sc = bitcast[i8, 1](SIMD[u8, 1](w[unsafe_offset=base + 192 + scale_index]))[0]
    var dbits = Int(w[unsafe_offset=base + 208]) | (Int(w[unsafe_offset=base + 209]) << 8)
    var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(dbits)))[0].cast[f32]()
    return d * Scalar[f32](Int(sc)) * Scalar[f32](q - 32)


@always_inline
def q6k_row_dot[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var acc = Scalar[f32](0)
    var k = Int(lane_id())
    while k < k_dim:
        acc += rebind[Scalar[bf16]](X[x_row, k]).cast[f32]() * q6k_value(W, row_base, k)
        k += WARP_SIZE
    return warp.sum(acc)


@always_inline
def q8_0_value(w: MutPointer[Scalar[u8], MutAnyOrigin], row_base: Int, k: Int) -> Scalar[f32]:
    var block = k // 32
    var in_block = k % 32
    var p = w.unsafe_offset(row_base + block * 34)
    var raw = p.unsafe_bitcast[Scalar[u16]]()[]
    var d = bitcast[f16, 1](SIMD[u16, 1](raw)).cast[f32]()[0]
    var q = p.unsafe_offset(2 + in_block).unsafe_bitcast[Scalar[i8]]()[]
    return (d * Scalar[f32](q)).cast[bf16]().cast[f32]()


@always_inline
def q8_0_row_dot[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // 32
    var acc = SIMD[f32, 16](0)
    var b = lane // 2
    var h = lane % 2
    while b < nb:
        var base = row_base + b * 34
        var raw = W.unsafe_offset(base).unsafe_bitcast[Scalar[u16]]()[]
        var d = bitcast[f16, 1](SIMD[u16, 1](raw)).cast[f32]()[0]
        var q = W.unsafe_offset(base + 2 + h * 16).unsafe_bitcast[Scalar[i8]]().load[width=16]()
        var v = (SIMD[f32, 16](d) * q.cast[f32]()).cast[bf16]().cast[f32]()
        var a = rebind[SIMD[bf16, 16]](Xv[x_row, 2 * b + h]).cast[f32]()
        acc = fma(v, a, acc)
        b += 16
    return warp.sum(acc.reduce_add())


comptime IQ4NL_BYTES = 18


@always_inline
def iq4nl_i8(n: SIMD[u8, 16]) -> SIMD[i8, 16]:
    var w = bitcast[DType.uint32, 4](n)
    var sel = w & 0x07070707
    var m = ((w >> 3) & 0x01010101) * 0xFF
    var o = SIMD[DType.uint32, 4](0)
    comptime for i in range(4):
        var lo = perm(UInt32(0xF6EADDCF), UInt32(0xBFAD9881), sel[i])
        var hi = perm(UInt32(0x71594535), UInt32(0x26190D01), sel[i])
        o[i] = (hi & m[i]) | (lo & ~m[i])
    return bitcast[i8, 16](o)


@always_inline
def iq4nl_lut(n: SIMD[u8, 16]) -> SIMD[f32, 16]:
    return iq4nl_i8(n).cast[f32]()


@always_inline
def iq4nl_half(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, h: Int) -> SIMD[f32, 16]:
    var raw = w.unsafe_offset(base).unsafe_bitcast[Scalar[u16]]()[]
    var d = bitcast[f16, 1](SIMD[u16, 1](raw)).cast[f32]()[0]
    var q = w.unsafe_offset(base + 2).load[width=16]()
    var n = (q >> 4) if h == 1 else (q & 15)
    return SIMD[f32, 16](d) * iq4nl_lut(n)


@always_inline
def iq4nl_row_dot[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // 32
    var acc = SIMD[f32, 16](0)
    var b = lane // 2
    var h = lane % 2
    while b < nb:
        var v = iq4nl_half(W, row_base + b * IQ4NL_BYTES, h)
        var a = rebind[SIMD[bf16, 16]](Xv[x_row, 2 * b + h]).cast[f32]()
        acc = fma(v, a, acc)
        b += 16
    return warp.sum(acc.reduce_add())


comptime KLane = Tuple[SIMD[i8, 16], SIMD[i8, 16], Scalar[f32], Scalar[f32], Scalar[f32], Scalar[f32], Int, Int]
comptime Q5K_BYTES = 176
comptime IQ4XS_BYTES = 136
comptime Q3K_BYTES = 110
comptime Q2K_BYTES = 84


@always_inline
def f16_at(w: MutPointer[Scalar[u8], MutAnyOrigin], off: Int) -> Scalar[f32]:
    return bitcast[f16, 1](SIMD[u16, 1](w.unsafe_offset(off).unsafe_bitcast[Scalar[u16]]()[]))[0].cast[f32]()


@always_inline
def q5k_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var pair = s // 2
    var half = (s % 2) * 16
    var h = bitcast[DType.uint32, 4](w.unsafe_offset(base).load[width=16]())
    var dd = bitcast[f16, 2](h[0])
    var d = dd[0].cast[f32]()
    var dm = dd[1].cast[f32]()
    var sm0 = q4k_sm_w(h, 2 * pair)
    var sm1 = q4k_sm_w(h, 2 * pair + 1)
    var qb = w.unsafe_offset(base + 48 + pair * 32 + half).load[width=16]()
    var qh = w.unsafe_offset(base + 16 + half).load[width=16]()
    var lo = (qb & 0x0F) | (((qh >> UInt8(2 * pair)) & 1) << 4)
    var hi = (qb >> 4) | (((qh >> UInt8(2 * pair + 1)) & 1) << 4)
    var k0 = pair * 64 + half
    return (bitcast[i8, 16](lo), bitcast[i8, 16](hi), d * Scalar[f32](sm0[0]), d * Scalar[f32](sm1[0]), dm * Scalar[f32](sm0[1]), dm * Scalar[f32](sm1[1]), k0, k0 + 32)


@always_inline
def iq4xs_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var sh = Int(w.unsafe_offset(base + 2).unsafe_bitcast[Scalar[u16]]()[])
    var ls = ((Int(w[unsafe_offset=base + 4 + s // 2]) >> (4 * (s % 2))) & 0xF) | (((sh >> (2 * s)) & 3) << 4)
    var dl = f16_at(w, base) * Scalar[f32](ls - 32)
    var q = w.unsafe_offset(base + 8 + s * 16).load[width=16]()
    return (iq4nl_i8(q & 15), iq4nl_i8(q >> 4), dl, dl, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)


@always_inline
def q3k_scale(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, i: Int) -> Int:
    var lo = (Int(w[unsafe_offset=base + 96 + i % 8]) >> (4 * (i // 8))) & 0xF
    var hi = (Int(w[unsafe_offset=base + 104 + i % 4]) >> (2 * (i // 4))) & 3
    return (lo | (hi << 4)) - 32


@always_inline
def q3k_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var h = s // 4
    var j = s % 4
    var d = f16_at(w, base + 108)
    var sh = UInt8(2 * j)
    var hb = UInt8(4 * h + j)
    var q0 = ((w.unsafe_offset(base + 32 + h * 32).load[width=16]() >> sh) & 3) | (((w.unsafe_offset(base).load[width=16]() >> hb) & 1) << 2)
    var q1 = ((w.unsafe_offset(base + 48 + h * 32).load[width=16]() >> sh) & 3) | (((w.unsafe_offset(base + 16).load[width=16]() >> hb) & 1) << 2)
    var i = h * 8 + 2 * j
    var k0 = h * 128 + j * 32
    return (bitcast[i8, 16](q0) - 4, bitcast[i8, 16](q1) - 4, d * Scalar[f32](q3k_scale(w, base, i)), d * Scalar[f32](q3k_scale(w, base, i + 1)), Scalar[f32](0), Scalar[f32](0), k0, k0 + 16)


@always_inline
def q2k_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var h = s // 4
    var j = s % 4
    var dd = bitcast[f16, 2](w.unsafe_offset(base + 80).unsafe_bitcast[Scalar[DType.uint32]]()[])
    var d = dd[0].cast[f32]()
    var dm = dd[1].cast[f32]()
    var scw = Int(w.unsafe_offset(base + h * 8 + 2 * j).unsafe_bitcast[Scalar[u16]]()[])
    var sc0 = scw & 0xFF
    var sc1 = scw >> 8
    var sh = UInt8(2 * j)
    var q0 = (w.unsafe_offset(base + 16 + h * 32).load[width=16]() >> sh) & 3
    var q1 = (w.unsafe_offset(base + 32 + h * 32).load[width=16]() >> sh) & 3
    var k0 = h * 128 + j * 32
    return (bitcast[i8, 16](q0), bitcast[i8, 16](q1), d * Scalar[f32](sc0 & 0xF), d * Scalar[f32](sc1 & 0xF), dm * Scalar[f32](sc0 >> 4), dm * Scalar[f32](sc1 >> 4), k0, k0 + 16)


@always_inline
def q4k_sm_w(h: SIMD[DType.uint32, 4], g: Int) -> Tuple[Int, Int]:
    var sh = UInt32(8 * (g % 4))
    var a = Int((h[1] >> sh) & 0xFF)
    var b = Int((h[2] >> sh) & 0xFF)
    var c = Int((h[3] >> sh) & 0xFF)
    if g < 4:
        return (a & 0x3F, b & 0x3F)
    return ((c & 0x0F) | ((a >> 2) & 0x30), (c >> 4) | ((b >> 2) & 0x30))


comptime IQ2XXS_GRID: Array[UInt64, 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
]


comptime IQ2XXS_BYTES = 66


@always_inline
def iq2_signed(g: UInt64, sg: Int) -> SIMD[i8, 8]:
    var v = bitcast[i8, 8](SIMD[DType.uint64, 1](g))
    var bits = SIMD[u8, 8](UInt8(sg | ((pop_count(sg) & 1) << 7))) & SIMD[u8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    return bits.ne(0).select(-v, v)


@always_inline
def gridv[N: Int, //, T: Array[UInt64, N]](i: Int) -> UInt64:
    ref t = global_constant[T]()
    return UnsafePointer(to=t).bitcast[UInt64]().unsafe_address_space_cast[AddressSpace.GLOBAL]()[unsafe_offset=i]


@always_inline
def iq2xxs_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var p = w.unsafe_offset(base + 2 + s * 8)
    var a0 = Int(p.unsafe_bitcast[Scalar[DType.uint32]]()[])
    var a1 = Int(p.unsafe_offset(4).unsafe_bitcast[Scalar[DType.uint32]]()[])
    var db = f16_at(w, base) * (Scalar[f32](0.5) + Scalar[f32](a1 >> 28)) * Scalar[f32](0.25)
    var q0 = iq2_signed(gridv[IQ2XXS_GRID](a0 & 0xFF), a1 & 127).join(iq2_signed(gridv[IQ2XXS_GRID]((a0 >> 8) & 0xFF), (a1 >> 7) & 127))
    var q1 = iq2_signed(gridv[IQ2XXS_GRID]((a0 >> 16) & 0xFF), (a1 >> 14) & 127).join(iq2_signed(gridv[IQ2XXS_GRID]((a0 >> 24) & 0xFF), (a1 >> 21) & 127))
    return (q0, q1, db, db, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)


comptime IQ2XS_GRID: Array[UInt64, 512] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
]

comptime IQ2XS_BYTES = 74


@always_inline
def iq2xs_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var d = f16_at(w, base)
    var sc = Int(w[unsafe_offset=base + 2 + 64 + s])
    var db0 = d * (Scalar[f32](0.5) + Scalar[f32](sc & 0xF)) * Scalar[f32](0.25)
    var db1 = d * (Scalar[f32](0.5) + Scalar[f32](sc >> 4)) * Scalar[f32](0.25)
    var qs = w.unsafe_offset(base + 2 + s * 8)
    var q0 = Int(qs.unsafe_bitcast[Scalar[DType.uint16]]()[])
    var q1 = Int(qs.unsafe_offset(2).unsafe_bitcast[Scalar[DType.uint16]]()[])
    var q2 = Int(qs.unsafe_offset(4).unsafe_bitcast[Scalar[DType.uint16]]()[])
    var q3 = Int(qs.unsafe_offset(6).unsafe_bitcast[Scalar[DType.uint16]]()[])
    var v0 = iq2_signed(gridv[IQ2XS_GRID](q0 & 511), q0 >> 9)
    var v1 = iq2_signed(gridv[IQ2XS_GRID](q1 & 511), q1 >> 9)
    var v2 = iq2_signed(gridv[IQ2XS_GRID](q2 & 511), q2 >> 9)
    var v3 = iq2_signed(gridv[IQ2XS_GRID](q3 & 511), q3 >> 9)
    return (v0.join(v1), v2.join(v3), db0, db1, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)
comptime IQ2S_GRID: Array[UInt64, 1024] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
]

comptime IQ2S_BYTES = 82

@always_inline
def iq2s_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var d = f16_at(w, base)
    var sc = Int(w[unsafe_offset=base + 2 + 64 + 8 + s])
    var db0 = d * (Scalar[f32](0.5) + Scalar[f32](sc & 0xF)) * Scalar[f32](0.25)
    var db1 = d * (Scalar[f32](0.5) + Scalar[f32](sc >> 4)) * Scalar[f32](0.25)
    var qh = Int(w[unsafe_offset=base + 2 + 64 + s])
    var qs = w.unsafe_offset(base + 2 + s * 4)
    var sg = w.unsafe_offset(base + 2 + 32 + s * 4)
    var g0 = Int(qs[unsafe_offset=0]) | ((qh << (8 - 0)) & 0x300)
    var g1 = Int(qs[unsafe_offset=1]) | ((qh << (8 - 2)) & 0x300)
    var g2 = Int(qs[unsafe_offset=2]) | ((qh << (8 - 4)) & 0x300)
    var g3 = Int(qs[unsafe_offset=3]) | ((qh << (8 - 6)) & 0x300)
    var v0 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ2S_GRID](g0)))
    var v1 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ2S_GRID](g1)))
    var v2 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ2S_GRID](g2)))
    var v3 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ2S_GRID](g3)))
    var m0 = SIMD[u8, 8](UInt8(Int(sg[unsafe_offset=0]))) & SIMD[u8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    var m1 = SIMD[u8, 8](UInt8(Int(sg[unsafe_offset=1]))) & SIMD[u8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    var m2 = SIMD[u8, 8](UInt8(Int(sg[unsafe_offset=2]))) & SIMD[u8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    var m3 = SIMD[u8, 8](UInt8(Int(sg[unsafe_offset=3]))) & SIMD[u8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    v0 = m0.ne(0).select(-v0, v0)
    v1 = m1.ne(0).select(-v1, v1)
    v2 = m2.ne(0).select(-v2, v2)
    v3 = m3.ne(0).select(-v3, v3)
    return (v0.join(v1), v2.join(v3), db0, db1, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)

comptime IQ3XXS_GRID: Array[UInt32, 256] = [
    UInt32(0x04040404), UInt32(0x04040414), UInt32(0x04040424), UInt32(0x04040c0c), UInt32(0x04040c1c), UInt32(0x04040c3e), UInt32(0x04041404), UInt32(0x04041414),
    UInt32(0x04041c0c), UInt32(0x04042414), UInt32(0x04043e1c), UInt32(0x04043e2c), UInt32(0x040c040c), UInt32(0x040c041c), UInt32(0x040c0c04), UInt32(0x040c0c14),
    UInt32(0x040c140c), UInt32(0x040c142c), UInt32(0x040c1c04), UInt32(0x040c1c14), UInt32(0x040c240c), UInt32(0x040c2c24), UInt32(0x040c3e04), UInt32(0x04140404),
    UInt32(0x04140414), UInt32(0x04140424), UInt32(0x04140c0c), UInt32(0x04141404), UInt32(0x04141414), UInt32(0x04141c0c), UInt32(0x04141c1c), UInt32(0x04141c3e),
    UInt32(0x04142c0c), UInt32(0x04142c3e), UInt32(0x04143e2c), UInt32(0x041c040c), UInt32(0x041c043e), UInt32(0x041c0c04), UInt32(0x041c0c14), UInt32(0x041c142c),
    UInt32(0x041c3e04), UInt32(0x04240c1c), UInt32(0x04241c3e), UInt32(0x04242424), UInt32(0x04242c3e), UInt32(0x04243e1c), UInt32(0x04243e2c), UInt32(0x042c040c),
    UInt32(0x042c043e), UInt32(0x042c1c14), UInt32(0x042c2c14), UInt32(0x04341c2c), UInt32(0x04343424), UInt32(0x043e0c04), UInt32(0x043e0c24), UInt32(0x043e0c34),
    UInt32(0x043e241c), UInt32(0x043e340c), UInt32(0x0c04040c), UInt32(0x0c04041c), UInt32(0x0c040c04), UInt32(0x0c040c14), UInt32(0x0c04140c), UInt32(0x0c04141c),
    UInt32(0x0c041c04), UInt32(0x0c041c14), UInt32(0x0c041c24), UInt32(0x0c04243e), UInt32(0x0c042c04), UInt32(0x0c0c0404), UInt32(0x0c0c0414), UInt32(0x0c0c0c0c),
    UInt32(0x0c0c1404), UInt32(0x0c0c1414), UInt32(0x0c14040c), UInt32(0x0c14041c), UInt32(0x0c140c04), UInt32(0x0c140c14), UInt32(0x0c14140c), UInt32(0x0c141c04),
    UInt32(0x0c143e14), UInt32(0x0c1c0404), UInt32(0x0c1c0414), UInt32(0x0c1c1404), UInt32(0x0c1c1c0c), UInt32(0x0c1c2434), UInt32(0x0c1c3434), UInt32(0x0c24040c),
    UInt32(0x0c24042c), UInt32(0x0c242c04), UInt32(0x0c2c1404), UInt32(0x0c2c1424), UInt32(0x0c2c2434), UInt32(0x0c2c3e0c), UInt32(0x0c34042c), UInt32(0x0c3e1414),
    UInt32(0x0c3e2404), UInt32(0x14040404), UInt32(0x14040414), UInt32(0x14040c0c), UInt32(0x14040c1c), UInt32(0x14041404), UInt32(0x14041414), UInt32(0x14041434),
    UInt32(0x14041c0c), UInt32(0x14042414), UInt32(0x140c040c), UInt32(0x140c041c), UInt32(0x140c042c), UInt32(0x140c0c04), UInt32(0x140c0c14), UInt32(0x140c140c),
    UInt32(0x140c1c04), UInt32(0x140c341c), UInt32(0x140c343e), UInt32(0x140c3e04), UInt32(0x14140404), UInt32(0x14140414), UInt32(0x14140c0c), UInt32(0x14140c3e),
    UInt32(0x14141404), UInt32(0x14141414), UInt32(0x14141c3e), UInt32(0x14142404), UInt32(0x14142c2c), UInt32(0x141c040c), UInt32(0x141c0c04), UInt32(0x141c0c24),
    UInt32(0x141c3e04), UInt32(0x141c3e24), UInt32(0x14241c2c), UInt32(0x14242c1c), UInt32(0x142c041c), UInt32(0x142c143e), UInt32(0x142c240c), UInt32(0x142c3e24),
    UInt32(0x143e040c), UInt32(0x143e041c), UInt32(0x143e0c34), UInt32(0x143e242c), UInt32(0x1c04040c), UInt32(0x1c040c04), UInt32(0x1c040c14), UInt32(0x1c04140c),
    UInt32(0x1c04141c), UInt32(0x1c042c04), UInt32(0x1c04342c), UInt32(0x1c043e14), UInt32(0x1c0c0404), UInt32(0x1c0c0414), UInt32(0x1c0c1404), UInt32(0x1c0c1c0c),
    UInt32(0x1c0c2424), UInt32(0x1c0c2434), UInt32(0x1c14040c), UInt32(0x1c14041c), UInt32(0x1c140c04), UInt32(0x1c14142c), UInt32(0x1c142c14), UInt32(0x1c143e14),
    UInt32(0x1c1c0c0c), UInt32(0x1c1c1c1c), UInt32(0x1c241c04), UInt32(0x1c24243e), UInt32(0x1c243e14), UInt32(0x1c2c0404), UInt32(0x1c2c0434), UInt32(0x1c2c1414),
    UInt32(0x1c2c2c2c), UInt32(0x1c340c24), UInt32(0x1c341c34), UInt32(0x1c34341c), UInt32(0x1c3e1c1c), UInt32(0x1c3e3404), UInt32(0x24040424), UInt32(0x24040c3e),
    UInt32(0x24041c2c), UInt32(0x24041c3e), UInt32(0x24042c1c), UInt32(0x24042c3e), UInt32(0x240c3e24), UInt32(0x24141404), UInt32(0x24141c3e), UInt32(0x24142404),
    UInt32(0x24143404), UInt32(0x24143434), UInt32(0x241c043e), UInt32(0x241c242c), UInt32(0x24240424), UInt32(0x24242c0c), UInt32(0x24243424), UInt32(0x242c142c),
    UInt32(0x242c241c), UInt32(0x242c3e04), UInt32(0x243e042c), UInt32(0x243e0c04), UInt32(0x243e0c14), UInt32(0x243e1c04), UInt32(0x2c040c14), UInt32(0x2c04240c),
    UInt32(0x2c043e04), UInt32(0x2c0c0404), UInt32(0x2c0c0434), UInt32(0x2c0c1434), UInt32(0x2c0c2c2c), UInt32(0x2c140c24), UInt32(0x2c141c14), UInt32(0x2c143e14),
    UInt32(0x2c1c0414), UInt32(0x2c1c2c1c), UInt32(0x2c240c04), UInt32(0x2c24141c), UInt32(0x2c24143e), UInt32(0x2c243e14), UInt32(0x2c2c0414), UInt32(0x2c2c1c0c),
    UInt32(0x2c342c04), UInt32(0x2c3e1424), UInt32(0x2c3e2414), UInt32(0x34041424), UInt32(0x34042424), UInt32(0x34042434), UInt32(0x34043424), UInt32(0x340c140c),
    UInt32(0x340c340c), UInt32(0x34140c3e), UInt32(0x34143424), UInt32(0x341c1c04), UInt32(0x341c1c34), UInt32(0x34242424), UInt32(0x342c042c), UInt32(0x342c2c14),
    UInt32(0x34341c1c), UInt32(0x343e041c), UInt32(0x343e140c), UInt32(0x3e04041c), UInt32(0x3e04042c), UInt32(0x3e04043e), UInt32(0x3e040c04), UInt32(0x3e041c14),
    UInt32(0x3e042c14), UInt32(0x3e0c1434), UInt32(0x3e0c2404), UInt32(0x3e140c14), UInt32(0x3e14242c), UInt32(0x3e142c14), UInt32(0x3e1c0404), UInt32(0x3e1c0c2c),
    UInt32(0x3e1c1c1c), UInt32(0x3e1c3404), UInt32(0x3e24140c), UInt32(0x3e24240c), UInt32(0x3e2c0404), UInt32(0x3e2c0414), UInt32(0x3e2c1424), UInt32(0x3e341c04),
]

comptime IQ3XXS_BYTES = 98

@always_inline
def gridv_u32[N: Int, //, T: Array[UInt32, N]](i: Int) -> UInt32:
    ref t = global_constant[T]()
    return UnsafePointer(to=t).bitcast[UInt32]().unsafe_address_space_cast[AddressSpace.GLOBAL]()[unsafe_offset=i]

@always_inline
def iq3xxs_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var d = f16_at(w, base)
    var aux = Int(w.unsafe_offset(base + 2 + 64 + s * 4).unsafe_bitcast[Scalar[DType.uint32]]()[])
    var db = d * (Scalar[f32](0.5) + Scalar[f32](aux >> 28)) * Scalar[f32](0.5)
    var qs = w.unsafe_offset(base + 2 + s * 8)
    var signs0 = (aux >> 0) & 127
    var signs1 = (aux >> 7) & 127
    var signs2 = (aux >> 14) & 127
    var signs3 = (aux >> 21) & 127
    var g0 = Int(qs[unsafe_offset=0]); var g1 = Int(qs[unsafe_offset=1])
    var g2 = Int(qs[unsafe_offset=2]); var g3 = Int(qs[unsafe_offset=3])
    var g4 = Int(qs[unsafe_offset=4]); var g5 = Int(qs[unsafe_offset=5])
    var g6 = Int(qs[unsafe_offset=6]); var g7 = Int(qs[unsafe_offset=7])
    var v0a = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g0)))
    var v0b = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g1)))
    var v1a = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g2)))
    var v1b = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g3)))
    var v2a = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g4)))
    var v2b = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g5)))
    var v3a = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g6)))
    var v3b = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3XXS_GRID](g7)))
    var s0 = SIMD[u8, 4](UInt8(signs0 | ((pop_count(signs0) & 1) << 7))) & SIMD[u8, 4](1,2,4,8)
    var t0 = SIMD[u8, 4](UInt8(signs0 | ((pop_count(signs0) & 1) << 7))) & SIMD[u8, 4](16,32,64,128)
    var s1 = SIMD[u8, 4](UInt8(signs1 | ((pop_count(signs1) & 1) << 7))) & SIMD[u8, 4](1,2,4,8)
    var t1 = SIMD[u8, 4](UInt8(signs1 | ((pop_count(signs1) & 1) << 7))) & SIMD[u8, 4](16,32,64,128)
    var s2 = SIMD[u8, 4](UInt8(signs2 | ((pop_count(signs2) & 1) << 7))) & SIMD[u8, 4](1,2,4,8)
    var t2 = SIMD[u8, 4](UInt8(signs2 | ((pop_count(signs2) & 1) << 7))) & SIMD[u8, 4](16,32,64,128)
    var s3 = SIMD[u8, 4](UInt8(signs3 | ((pop_count(signs3) & 1) << 7))) & SIMD[u8, 4](1,2,4,8)
    var t3 = SIMD[u8, 4](UInt8(signs3 | ((pop_count(signs3) & 1) << 7))) & SIMD[u8, 4](16,32,64,128)
    var o0 = s0.ne(0).select(-v0a, v0a).join(t0.ne(0).select(-v0b, v0b))
    var o1 = s1.ne(0).select(-v1a, v1a).join(t1.ne(0).select(-v1b, v1b))
    var o2 = s2.ne(0).select(-v2a, v2a).join(t2.ne(0).select(-v2b, v2b))
    var o3 = s3.ne(0).select(-v3a, v3a).join(t3.ne(0).select(-v3b, v3b))
    return (o0.join(o1), o2.join(o3), db, db, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)

comptime IQ3S_GRID: Array[UInt32, 512] = [
    UInt32(0x01010101), UInt32(0x01010103), UInt32(0x01010105), UInt32(0x0101010b), UInt32(0x0101010f), UInt32(0x01010301), UInt32(0x01010303), UInt32(0x01010305),
    UInt32(0x01010309), UInt32(0x0101030d), UInt32(0x01010501), UInt32(0x01010503), UInt32(0x0101050b), UInt32(0x01010707), UInt32(0x01010901), UInt32(0x01010905),
    UInt32(0x0101090b), UInt32(0x0101090f), UInt32(0x01010b03), UInt32(0x01010b07), UInt32(0x01010d01), UInt32(0x01010d05), UInt32(0x01010f03), UInt32(0x01010f09),
    UInt32(0x01010f0f), UInt32(0x01030101), UInt32(0x01030103), UInt32(0x01030105), UInt32(0x01030109), UInt32(0x01030301), UInt32(0x01030303), UInt32(0x0103030b),
    UInt32(0x01030501), UInt32(0x01030507), UInt32(0x0103050f), UInt32(0x01030703), UInt32(0x0103070b), UInt32(0x01030909), UInt32(0x01030d03), UInt32(0x01030d0b),
    UInt32(0x01030f05), UInt32(0x01050101), UInt32(0x01050103), UInt32(0x0105010b), UInt32(0x0105010f), UInt32(0x01050301), UInt32(0x01050307), UInt32(0x0105030d),
    UInt32(0x01050503), UInt32(0x0105050b), UInt32(0x01050701), UInt32(0x01050709), UInt32(0x01050905), UInt32(0x0105090b), UInt32(0x0105090f), UInt32(0x01050b03),
    UInt32(0x01050b07), UInt32(0x01050f01), UInt32(0x01050f07), UInt32(0x01070107), UInt32(0x01070303), UInt32(0x0107030b), UInt32(0x01070501), UInt32(0x01070505),
    UInt32(0x01070703), UInt32(0x01070707), UInt32(0x0107070d), UInt32(0x01070909), UInt32(0x01070b01), UInt32(0x01070b05), UInt32(0x01070d0f), UInt32(0x01070f03),
    UInt32(0x01070f0b), UInt32(0x01090101), UInt32(0x01090307), UInt32(0x0109030f), UInt32(0x01090503), UInt32(0x01090509), UInt32(0x01090705), UInt32(0x01090901),
    UInt32(0x01090907), UInt32(0x01090b03), UInt32(0x01090f01), UInt32(0x010b0105), UInt32(0x010b0109), UInt32(0x010b0501), UInt32(0x010b0505), UInt32(0x010b050d),
    UInt32(0x010b0707), UInt32(0x010b0903), UInt32(0x010b090b), UInt32(0x010b090f), UInt32(0x010b0d0d), UInt32(0x010b0f07), UInt32(0x010d010d), UInt32(0x010d0303),
    UInt32(0x010d0307), UInt32(0x010d0703), UInt32(0x010d0b05), UInt32(0x010d0f03), UInt32(0x010f0101), UInt32(0x010f0105), UInt32(0x010f0109), UInt32(0x010f0501),
    UInt32(0x010f0505), UInt32(0x010f050d), UInt32(0x010f0707), UInt32(0x010f0b01), UInt32(0x010f0b09), UInt32(0x03010101), UInt32(0x03010103), UInt32(0x03010105),
    UInt32(0x03010109), UInt32(0x03010301), UInt32(0x03010303), UInt32(0x03010307), UInt32(0x0301030b), UInt32(0x0301030f), UInt32(0x03010501), UInt32(0x03010505),
    UInt32(0x03010703), UInt32(0x03010709), UInt32(0x0301070d), UInt32(0x03010b09), UInt32(0x03010b0d), UInt32(0x03010d03), UInt32(0x03010f05), UInt32(0x03030101),
    UInt32(0x03030103), UInt32(0x03030107), UInt32(0x0303010d), UInt32(0x03030301), UInt32(0x03030309), UInt32(0x03030503), UInt32(0x03030701), UInt32(0x03030707),
    UInt32(0x03030903), UInt32(0x03030b01), UInt32(0x03030b05), UInt32(0x03030f01), UInt32(0x03030f0d), UInt32(0x03050101), UInt32(0x03050305), UInt32(0x0305030b),
    UInt32(0x0305030f), UInt32(0x03050501), UInt32(0x03050509), UInt32(0x03050705), UInt32(0x03050901), UInt32(0x03050907), UInt32(0x03050b0b), UInt32(0x03050d01),
    UInt32(0x03050f05), UInt32(0x03070103), UInt32(0x03070109), UInt32(0x0307010f), UInt32(0x03070301), UInt32(0x03070307), UInt32(0x03070503), UInt32(0x0307050f),
    UInt32(0x03070701), UInt32(0x03070709), UInt32(0x03070903), UInt32(0x03070d05), UInt32(0x03070f01), UInt32(0x03090107), UInt32(0x0309010b), UInt32(0x03090305),
    UInt32(0x03090309), UInt32(0x03090703), UInt32(0x03090707), UInt32(0x03090905), UInt32(0x0309090d), UInt32(0x03090b01), UInt32(0x03090b09), UInt32(0x030b0103),
    UInt32(0x030b0301), UInt32(0x030b0307), UInt32(0x030b0503), UInt32(0x030b0701), UInt32(0x030b0705), UInt32(0x030b0b03), UInt32(0x030d0501), UInt32(0x030d0509),
    UInt32(0x030d050f), UInt32(0x030d0909), UInt32(0x030d090d), UInt32(0x030f0103), UInt32(0x030f0107), UInt32(0x030f0301), UInt32(0x030f0305), UInt32(0x030f0503),
    UInt32(0x030f070b), UInt32(0x030f0903), UInt32(0x030f0d05), UInt32(0x030f0f01), UInt32(0x05010101), UInt32(0x05010103), UInt32(0x05010107), UInt32(0x0501010b),
    UInt32(0x0501010f), UInt32(0x05010301), UInt32(0x05010305), UInt32(0x05010309), UInt32(0x0501030d), UInt32(0x05010503), UInt32(0x05010507), UInt32(0x0501050f),
    UInt32(0x05010701), UInt32(0x05010705), UInt32(0x05010903), UInt32(0x05010907), UInt32(0x0501090b), UInt32(0x05010b01), UInt32(0x05010b05), UInt32(0x05010d0f),
    UInt32(0x05010f01), UInt32(0x05010f07), UInt32(0x05010f0b), UInt32(0x05030101), UInt32(0x05030105), UInt32(0x05030301), UInt32(0x05030307), UInt32(0x0503030f),
    UInt32(0x05030505), UInt32(0x0503050b), UInt32(0x05030703), UInt32(0x05030709), UInt32(0x05030905), UInt32(0x05030b03), UInt32(0x05050103), UInt32(0x05050109),
    UInt32(0x0505010f), UInt32(0x05050503), UInt32(0x05050507), UInt32(0x05050701), UInt32(0x0505070f), UInt32(0x05050903), UInt32(0x05050b07), UInt32(0x05050b0f),
    UInt32(0x05050f03), UInt32(0x05050f09), UInt32(0x05070101), UInt32(0x05070105), UInt32(0x0507010b), UInt32(0x05070303), UInt32(0x05070505), UInt32(0x05070509),
    UInt32(0x05070703), UInt32(0x05070707), UInt32(0x05070905), UInt32(0x05070b01), UInt32(0x05070d0d), UInt32(0x05090103), UInt32(0x0509010f), UInt32(0x05090501),
    UInt32(0x05090507), UInt32(0x05090705), UInt32(0x0509070b), UInt32(0x05090903), UInt32(0x05090f05), UInt32(0x05090f0b), UInt32(0x050b0109), UInt32(0x050b0303),
    UInt32(0x050b0505), UInt32(0x050b070f), UInt32(0x050b0901), UInt32(0x050b0b07), UInt32(0x050b0f01), UInt32(0x050d0101), UInt32(0x050d0105), UInt32(0x050d010f),
    UInt32(0x050d0503), UInt32(0x050d0b0b), UInt32(0x050d0d03), UInt32(0x050f010b), UInt32(0x050f0303), UInt32(0x050f050d), UInt32(0x050f0701), UInt32(0x050f0907),
    UInt32(0x050f0b01), UInt32(0x07010105), UInt32(0x07010303), UInt32(0x07010307), UInt32(0x0701030b), UInt32(0x0701030f), UInt32(0x07010505), UInt32(0x07010703),
    UInt32(0x07010707), UInt32(0x0701070b), UInt32(0x07010905), UInt32(0x07010909), UInt32(0x0701090f), UInt32(0x07010b03), UInt32(0x07010d07), UInt32(0x07010f03),
    UInt32(0x07030103), UInt32(0x07030107), UInt32(0x0703010b), UInt32(0x07030309), UInt32(0x07030503), UInt32(0x07030507), UInt32(0x07030901), UInt32(0x07030d01),
    UInt32(0x07030f05), UInt32(0x07030f0d), UInt32(0x07050101), UInt32(0x07050305), UInt32(0x07050501), UInt32(0x07050705), UInt32(0x07050709), UInt32(0x07050b01),
    UInt32(0x07070103), UInt32(0x07070301), UInt32(0x07070309), UInt32(0x07070503), UInt32(0x07070507), UInt32(0x0707050f), UInt32(0x07070701), UInt32(0x07070903),
    UInt32(0x07070907), UInt32(0x0707090f), UInt32(0x07070b0b), UInt32(0x07070f07), UInt32(0x07090107), UInt32(0x07090303), UInt32(0x0709030d), UInt32(0x07090505),
    UInt32(0x07090703), UInt32(0x07090b05), UInt32(0x07090d01), UInt32(0x07090d09), UInt32(0x070b0103), UInt32(0x070b0301), UInt32(0x070b0305), UInt32(0x070b050b),
    UInt32(0x070b0705), UInt32(0x070b0909), UInt32(0x070b0b0d), UInt32(0x070b0f07), UInt32(0x070d030d), UInt32(0x070d0903), UInt32(0x070f0103), UInt32(0x070f0107),
    UInt32(0x070f0501), UInt32(0x070f0505), UInt32(0x070f070b), UInt32(0x09010101), UInt32(0x09010109), UInt32(0x09010305), UInt32(0x09010501), UInt32(0x09010509),
    UInt32(0x0901050f), UInt32(0x09010705), UInt32(0x09010903), UInt32(0x09010b01), UInt32(0x09010f01), UInt32(0x09030105), UInt32(0x0903010f), UInt32(0x09030303),
    UInt32(0x09030307), UInt32(0x09030505), UInt32(0x09030701), UInt32(0x0903070b), UInt32(0x09030907), UInt32(0x09030b03), UInt32(0x09030b0b), UInt32(0x09050103),
    UInt32(0x09050107), UInt32(0x09050301), UInt32(0x0905030b), UInt32(0x09050503), UInt32(0x09050707), UInt32(0x09050901), UInt32(0x09050b0f), UInt32(0x09050d05),
    UInt32(0x09050f01), UInt32(0x09070109), UInt32(0x09070303), UInt32(0x09070307), UInt32(0x09070501), UInt32(0x09070505), UInt32(0x09070703), UInt32(0x0907070b),
    UInt32(0x09090101), UInt32(0x09090105), UInt32(0x09090509), UInt32(0x0909070f), UInt32(0x09090901), UInt32(0x09090f03), UInt32(0x090b010b), UInt32(0x090b010f),
    UInt32(0x090b0503), UInt32(0x090b0d05), UInt32(0x090d0307), UInt32(0x090d0709), UInt32(0x090d0d01), UInt32(0x090f0301), UInt32(0x090f030b), UInt32(0x090f0701),
    UInt32(0x090f0907), UInt32(0x090f0b03), UInt32(0x0b010105), UInt32(0x0b010301), UInt32(0x0b010309), UInt32(0x0b010505), UInt32(0x0b010901), UInt32(0x0b010909),
    UInt32(0x0b01090f), UInt32(0x0b010b05), UInt32(0x0b010d0d), UInt32(0x0b010f09), UInt32(0x0b030103), UInt32(0x0b030107), UInt32(0x0b03010b), UInt32(0x0b030305),
    UInt32(0x0b030503), UInt32(0x0b030705), UInt32(0x0b030f05), UInt32(0x0b050101), UInt32(0x0b050303), UInt32(0x0b050507), UInt32(0x0b050701), UInt32(0x0b05070d),
    UInt32(0x0b050b07), UInt32(0x0b070105), UInt32(0x0b07010f), UInt32(0x0b070301), UInt32(0x0b07050f), UInt32(0x0b070909), UInt32(0x0b070b03), UInt32(0x0b070d0b),
    UInt32(0x0b070f07), UInt32(0x0b090103), UInt32(0x0b090109), UInt32(0x0b090501), UInt32(0x0b090705), UInt32(0x0b09090d), UInt32(0x0b0b0305), UInt32(0x0b0b050d),
    UInt32(0x0b0b0b03), UInt32(0x0b0b0b07), UInt32(0x0b0d0905), UInt32(0x0b0f0105), UInt32(0x0b0f0109), UInt32(0x0b0f0505), UInt32(0x0d010303), UInt32(0x0d010307),
    UInt32(0x0d01030b), UInt32(0x0d010703), UInt32(0x0d010707), UInt32(0x0d010d01), UInt32(0x0d030101), UInt32(0x0d030501), UInt32(0x0d03050f), UInt32(0x0d030d09),
    UInt32(0x0d050305), UInt32(0x0d050709), UInt32(0x0d050905), UInt32(0x0d050b0b), UInt32(0x0d050d05), UInt32(0x0d050f01), UInt32(0x0d070101), UInt32(0x0d070309),
    UInt32(0x0d070503), UInt32(0x0d070901), UInt32(0x0d09050b), UInt32(0x0d090907), UInt32(0x0d090d05), UInt32(0x0d0b0101), UInt32(0x0d0b0107), UInt32(0x0d0b0709),
    UInt32(0x0d0b0d01), UInt32(0x0d0d010b), UInt32(0x0d0d0901), UInt32(0x0d0f0303), UInt32(0x0d0f0307), UInt32(0x0f010101), UInt32(0x0f010109), UInt32(0x0f01010f),
    UInt32(0x0f010501), UInt32(0x0f010505), UInt32(0x0f01070d), UInt32(0x0f010901), UInt32(0x0f010b09), UInt32(0x0f010d05), UInt32(0x0f030105), UInt32(0x0f030303),
    UInt32(0x0f030509), UInt32(0x0f030907), UInt32(0x0f03090b), UInt32(0x0f050103), UInt32(0x0f050109), UInt32(0x0f050301), UInt32(0x0f05030d), UInt32(0x0f050503),
    UInt32(0x0f050701), UInt32(0x0f050b03), UInt32(0x0f070105), UInt32(0x0f070705), UInt32(0x0f07070b), UInt32(0x0f070b07), UInt32(0x0f090103), UInt32(0x0f09010b),
    UInt32(0x0f090307), UInt32(0x0f090501), UInt32(0x0f090b01), UInt32(0x0f0b0505), UInt32(0x0f0b0905), UInt32(0x0f0d0105), UInt32(0x0f0d0703), UInt32(0x0f0f0101),
]

comptime IQ3S_BYTES = 110

@always_inline
def _iq3s_pair(qs: MutPointer[Scalar[u8], MutAnyOrigin], l: Int, qhbyte: Int, signs: Int) -> SIMD[i8, 8]:
    var g1i = Int(qs[unsafe_offset=2 * l]) | ((qhbyte << (8 - 2 * l)) & 256)
    var g2i = Int(qs[unsafe_offset=2 * l + 1]) | ((qhbyte << (7 - 2 * l)) & 256)
    var a = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3S_GRID](g1i)))
    var b = bitcast[i8, 4](SIMD[DType.uint32, 1](gridv_u32[IQ3S_GRID](g2i)))
    var sa = SIMD[u8, 4](UInt8(signs)) & SIMD[u8, 4](1, 2, 4, 8)
    var sb = SIMD[u8, 4](UInt8(signs)) & SIMD[u8, 4](16, 32, 64, 128)
    return sa.ne(0).select(-a, a).join(sb.ne(0).select(-b, b))

@always_inline
def iq3s_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var d = f16_at(w, base)
    var pair = s >> 1
    var sub = s & 1
    var sc = Int(w[unsafe_offset=base + 2 + 64 + 8 + 32 + pair])
    var dl = d * Scalar[f32](1 + 2 * ((sc >> (4 * sub)) & 0xF))
    var qhbyte = Int(w[unsafe_offset=base + 2 + 64 + pair * 2 + sub])
    var qs = w.unsafe_offset(base + 2 + pair * 16 + sub * 8)
    var sgp = w.unsafe_offset(base + 2 + 64 + 8 + pair * 8 + sub * 4)
    var p0 = _iq3s_pair(qs, 0, qhbyte, Int(sgp[unsafe_offset=0]))
    var p1 = _iq3s_pair(qs, 1, qhbyte, Int(sgp[unsafe_offset=1]))
    var p2 = _iq3s_pair(qs, 2, qhbyte, Int(sgp[unsafe_offset=2]))
    var p3 = _iq3s_pair(qs, 3, qhbyte, Int(sgp[unsafe_offset=3]))
    return (p0.join(p1), p2.join(p3), dl, dl, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)

comptime IQ1S_GRID: Array[UInt64, 2048] = [
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101,
    0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100,
    0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000,
    0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001,
    0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00,
    0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff,
    0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff,
    0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101,
    0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000,
    0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01,
    0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00,
    0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff,
    0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff,
    0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101,
    0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff,
    0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001,
    0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff,
    0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000,
    0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01,
    0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000,
    0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000,
    0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff,
    0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff,
    0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000,
    0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00,
    0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100,
    0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00,
    0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000,
    0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff,
    0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000,
    0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100,
    0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101,
    0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000,
    0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01,
    0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000,
    0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101,
    0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff,
    0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001,
    0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000,
    0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00,
    0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01,
    0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff,
    0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00,
    0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff,
    0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000,
    0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff,
    0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00,
    0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001,
    0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100,
    0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101,
    0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00,
    0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000,
    0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff,
    0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101,
    0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100,
    0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01,
    0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00,
    0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101,
    0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001,
    0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00,
    0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100,
    0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01,
    0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101,
    0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100,
    0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff,
    0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000,
    0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000,
    0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101,
    0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01,
    0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001,
    0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff,
    0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000,
    0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff,
    0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000,
    0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00,
    0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000,
    0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff,
    0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000,
    0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000,
    0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000,
    0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff,
    0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101,
    0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff,
    0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff,
    0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff,
    0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff,
    0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001,
    0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01,
    0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100,
    0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff,
    0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01,
    0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100,
    0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000,
    0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000,
    0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001,
    0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00,
    0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00,
    0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff,
    0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101,
    0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff,
    0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff,
    0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000,
    0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100,
    0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100,
    0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00,
    0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff,
    0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff,
    0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00,
    0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00,
    0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff,
    0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001,
    0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101,
    0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000,
    0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000,
    0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000,
    0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101,
    0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101,
    0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff,
    0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff,
    0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100,
    0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101,
    0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01,
    0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01,
    0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00,
    0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff,
    0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001,
    0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff,
    0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff,
    0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000,
    0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100,
    0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff,
    0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000,
    0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01,
    0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100,
    0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101,
    0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01,
    0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff,
    0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff,
    0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001,
    0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff,
    0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00,
    0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100,
    0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001,
    0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff,
    0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01,
    0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001,
    0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101,
    0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00,
    0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001,
    0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000,
    0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001,
    0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000,
    0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00,
    0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff,
    0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001,
    0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100,
    0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00,
    0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001,
    0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff,
    0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100,
    0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101,
    0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff,
    0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00,
    0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff,
    0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100,
    0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00,
    0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff,
    0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001,
    0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff,
    0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff,
    0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001,
    0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101,
    0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001,
    0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101,
    0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff,
    0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101,
    0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff,
    0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff,
    0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000,
    0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff,
    0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff,
    0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100,
    0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100,
    0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001,
    0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000,
    0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00,
    0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001,
    0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101,
    0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000,
    0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000,
    0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff,
    0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000,
    0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff,
    0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01,
    0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000,
    0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff,
    0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff,
    0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00,
    0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000,
    0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001,
    0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000,
    0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000,
    0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000,
    0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001,
    0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001,
    0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000,
    0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000,
    0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001,
    0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001,
    0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000,
    0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100,
    0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001,
    0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff,
    0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00,
    0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100,
    0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff,
    0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff,
    0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff,
    0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff,
    0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001,
    0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000,
    0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff,
    0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001,
    0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000,
    0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff,
    0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000,
    0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00,
    0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff,
    0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00,
    0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000,
    0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff,
    0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff,
    0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100,
    0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101,
    0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff,
    0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000,
    0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00,
    0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff,
    0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00,
    0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff,
    0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00,
    0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01,
    0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000,
    0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff,
    0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001,
    0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01,
    0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00,
    0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001,
    0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101,
    0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000,
    0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
]


comptime IQ1M_BYTES = 56


@always_inline
def iq1m_part(w: MutPointer[Scalar[u8], MutAnyOrigin], qs: Int, qh: Int) -> SIMD[i8, 16]:
    var h = Int(w[unsafe_offset=qh])
    var g0 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ1S_GRID](Int(w[unsafe_offset=qs]) | ((h << 8) & 0x700))))
    var g1 = bitcast[i8, 8](SIMD[DType.uint64, 1](gridv[IQ1S_GRID](Int(w[unsafe_offset=qs + 1]) | ((h << 4) & 0x700))))
    var d0 = Int8(-1) if h & 0x08 else Int8(1)
    var d1 = Int8(-1) if h & 0x80 else Int8(1)
    return (g0 * 8 + d0).join(g1 * 8 + d1)


@always_inline
def iq1m_lane(w: MutPointer[Scalar[u8], MutAnyOrigin], base: Int, s: Int) -> KLane:
    var sc = w.unsafe_offset(base + 48).unsafe_bitcast[Scalar[u16]]()
    var u = (Int(sc[0]) >> 12) | ((Int(sc[1]) >> 8) & 0x00F0) | ((Int(sc[2]) >> 4) & 0x0F00) | (Int(sc[3]) & 0xF000)
    var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(u)))[0].cast[f32]()
    var sw = Int(sc[s // 2]) >> (6 * (s % 2))
    var dl1 = d * Scalar[f32](2 * (sw & 7) + 1) * Scalar[f32](0.125)
    var dl2 = d * Scalar[f32](2 * ((sw >> 3) & 7) + 1) * Scalar[f32](0.125)
    var q0 = iq1m_part(w, base + s * 4, base + 32 + s * 2)
    var q1 = iq1m_part(w, base + s * 4 + 2, base + 32 + s * 2 + 1)
    return (q0, q1, dl1, dl2, Scalar[f32](0), Scalar[f32](0), s * 32, s * 32 + 16)


@always_inline
def kq_row_dot[
    lane_fn: def(MutPointer[Scalar[u8], MutAnyOrigin], Int, Int) thin -> KLane,
    BYTES: Int,
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // 256
    var acc = SIMD[f32, 16](0)
    var b = lane // 8
    var s = lane % 8
    while b < nb:
        var r = lane_fn(W, row_base + b * BYTES, s)
        var v0 = SIMD[f32, 16](r[2]) * r[0].cast[f32]() - SIMD[f32, 16](r[4])
        var v1 = SIMD[f32, 16](r[3]) * r[1].cast[f32]() - SIMD[f32, 16](r[5])
        var a0 = rebind[SIMD[bf16, 16]](Xv[x_row, (b * 256 + r[6]) // 16]).cast[f32]()
        var a1 = rebind[SIMD[bf16, 16]](Xv[x_row, (b * 256 + r[7]) // 16]).cast[f32]()
        acc = fma(v0, a0, fma(v1, a1, acc))
        b += 4
    return warp.sum(acc.reduce_add())


@always_inline
def kq_q8_row_dot[
    lane_fn: def(MutPointer[Scalar[u8], MutAnyOrigin], Int, Int) thin -> KLane,
    BYTES: Int,
    HAS_MIN: Bool,
](
    Aq: MutPointer[Scalar[i8], MutAnyOrigin],
    As: MutPointer[Scalar[f16], MutAnyOrigin],
    a_base: Int,
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    row_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    var lane = Int(lane_id())
    var nb = k_dim // 256
    var acc = Scalar[f32](0)
    var b = lane // 8
    var s = lane % 8
    var ones = Int32(0x01010101)
    while b < nb:
        var r = lane_fn(W, row_base + b * BYTES, s)
        var k0 = a_base + b * 256 + r[6]
        var k1 = a_base + b * 256 + r[7]
        var w0 = bitcast[DType.int32, 4](r[0])
        var w1 = bitcast[DType.int32, 4](r[1])
        var x0 = bitcast[DType.int32, 4](Aq.unsafe_offset(k0).load[width=16]())
        var x1 = bitcast[DType.int32, 4](Aq.unsafe_offset(k1).load[width=16]())
        var d0 = Int32(0)
        var d1 = Int32(0)
        var s0 = Int32(0)
        var s1 = Int32(0)
        comptime for i in range(4):
            d0 = sdot4(w0[i], x0[i], d0, False)
            d1 = sdot4(w1[i], x1[i], d1, False)
            comptime if HAS_MIN:
                s0 = sdot4(ones, x0[i], s0, False)
                s1 = sdot4(ones, x1[i], s1, False)
        var t0 = r[2] * Scalar[f32](d0) - r[4] * Scalar[f32](s0)
        var t1 = r[3] * Scalar[f32](d1) - r[5] * Scalar[f32](s1)
        acc = fma(As[unsafe_offset=k0 // 32].cast[f32](), t0, fma(As[unsafe_offset=k1 // 32].cast[f32](), t1, acc))
        b += 4
    return warp.sum(acc)

@always_inline
def q8d_row_dot[
    XLayout: TensorLayout,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    x_row: Int,
    q_base: Int,
    s_base: Int,
    k_dim: Int,
) -> Scalar[f32]:
    comptime assert X.flat_rank == 2
    var lane = Int(lane_id())
    var Xv = X.vectorize[1, 16]()
    var nb = k_dim // 32
    var acc = SIMD[f32, 16](0)
    var b = lane // 2
    var h = lane % 2
    while b < nb:
        var raw = W.unsafe_offset(s_base + b * 2).unsafe_bitcast[Scalar[u16]]()[]
        var d = bitcast[f16, 1](SIMD[u16, 1](raw)).cast[f32]()[0]
        var q = W.unsafe_offset(q_base + b * 32 + h * 16).unsafe_bitcast[Scalar[i8]]().load[width=16]()
        var v = (SIMD[f32, 16](d) * q.cast[f32]()).cast[bf16]().cast[f32]()
        var a = rebind[SIMD[bf16, 16]](Xv[x_row, 2 * b + h]).cast[f32]()
        acc = fma(v, a, acc)
        b += 16
    return warp.sum(acc.reduce_add())


def moe_embed_q8_0_pos[
    OLayout: TensorLayout, KLayout: TensorLayout,
](
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    Toks: TileTensor[i32, KLayout, MutAnyOrigin],
    pos: Int32,
    n: Int32,
    row_bytes: Int32,
):
    comptime assert O.flat_rank == 2 and Toks.flat_rank == 1
    var idx = global_idx.x
    if idx >= Int(n):
        return
    var token = Int(rebind[Scalar[i32]](Toks[Int(pos) + Int(block_idx.y)]))
    var row_base = token * Int(row_bytes)
    O[block_idx.y, idx] = rebind[O.ElementType](q8_0_value(W, row_base, idx))


def moe_matmul_q8d_m1[
    OLayout: TensorLayout, ALayout: TensorLayout,
](
    A: TileTensor[bf16, ALayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
    k_dim: Int32,
    s_off: Int32,
):
    comptime assert A.flat_rank == 2 and O.flat_rank == 1
    var row = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if row >= Int(n):
        return
    var k = Int(k_dim)
    var dot = q8d_row_dot(A, W, 0, row * k, Int(s_off) + row * (k // 32) * 2, k)
    if lane_id() == 0:
        O[row] = rebind[O.ElementType](dot)


def moe_matmul_q8d_m1x[
    ALayout: TensorLayout,
](
    A: TileTensor[bf16, ALayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    w1: Int64,
    O1: MutPointer[Scalar[f32], MutAnyOrigin],
    n1: Int32,
    w2: Int64,
    O2: MutPointer[Scalar[f32], MutAnyOrigin],
    n2: Int32,
    w3: Int64,
    O3: MutPointer[Scalar[f32], MutAnyOrigin],
    n3: Int32,
    k_dim: Int32,
):
    comptime assert A.flat_rank == 2
    var row = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var k = Int(k_dim)
    var wo = Int(w1)
    var O = O1
    var n = Int(n1)
    if row >= n:
        row -= n
        wo = Int(w2)
        O = O2
        n = Int(n2)
        if row >= n:
            row -= n
            wo = Int(w3)
            O = O3
            n = Int(n3)
            if row >= n:
                return
    var dot = q8d_row_dot(A, W.unsafe_offset(wo), 0, row * k, n * k + row * (k // 32) * 2, k)
    if lane_id() == 0:
        O[unsafe_offset=row] = dot


def moe_matmul_q8d_m1_add[
    OLayout: TensorLayout, ALayout: TensorLayout, XLayout: TensorLayout,
](
    A: TileTensor[bf16, ALayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    n: Int32,
    k_dim: Int32,
    s_off: Int32,
):
    comptime assert A.flat_rank == 2 and O.flat_rank == 1 and X.flat_rank == 1
    var row = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if row >= Int(n):
        return
    var k = Int(k_dim)
    var dot = q8d_row_dot(A, W, 0, row * k, Int(s_off) + row * (k // 32) * 2, k)
    if lane_id() == 0:
        O[row] = rebind[O.ElementType](dot)
        X[row] = rebind[X.ElementType](rebind[Scalar[f32]](X[row]) + dot)


def moe_gate_up_q8_0[
    NSEL: Int, FFN: Int,
    XLayout: TensorLayout, ILayout: TensorLayout, HLayout: TensorLayout, out_dt: DType = f32,
](
    X: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HO: TileTensor[out_dt, HLayout, MutAnyOrigin],
    k_dim: Int32,
    row_bytes: Int32,
    up_offset: Int32,
):
    comptime assert X.flat_rank == 2 and IDX.flat_rank == 1 and HO.flat_rank == 1
    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return
    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row_base = (e * FFN + r) * Int(row_bytes)
    var g = q8_0_row_dot(X, W, 0, row_base, Int(k_dim))
    var u = q8_0_row_dot(X, W, 0, row_base + Int(up_offset), Int(k_dim))
    if lane_id() == 0:
        HO[wid] = rebind[HO.ElementType]((g / (Scalar[f32](1) + exp(-g)) * u).cast[out_dt]())


def moe_down_q8_0[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    OLayout: TensorLayout,
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
    row_bytes: Int32,
):
    comptime assert Hb.flat_rank == 2 and IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if c >= Int(n):
        return
    var out = Scalar[f32](0)
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row_base = (e * Int(n) + c) * Int(row_bytes)
        out += rebind[Scalar[f32]](WT[j]) * q8_0_row_dot(Hb, WD, j, row_base, FFN)
    if lane_id() == 0:
        O[c] = rebind[O.ElementType](out)


def moe_down_q8_0_res[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    ALayout: TensorLayout, XLayout: TensorLayout,
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    A: TileTensor[f32, ALayout, MutAnyOrigin],
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    n: Int32,
    row_bytes: Int32,
):
    comptime assert Hb.flat_rank == 2 and IDX.flat_rank == 1 and WT.flat_rank == 1 and A.flat_rank == 1 and X.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if c >= Int(n):
        return
    var out = Scalar[f32](0)
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row_base = (e * Int(n) + c) * Int(row_bytes)
        out += rebind[Scalar[f32]](WT[j]) * q8_0_row_dot(Hb, WD, j, row_base, FFN)
    if lane_id() == 0:
        X[c] = rebind[X.ElementType](
            rebind[Scalar[f32]](X[c]) + rebind[Scalar[f32]](A[c]) + out
        )


def amar_moe_gate_up_q4k[
    NSEL: Int, FFN: Int,
    XLayout: TensorLayout, ILayout: TensorLayout, HLayout: TensorLayout
](
    Xb: TileTensor[bf16, XLayout, MutAnyOrigin],
    WG: MutPointer[Scalar[u8], MutAnyOrigin],
    WU: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HO: TileTensor[f32, HLayout, MutAnyOrigin],
    k_dim: Int32,
):
    comptime assert Xb.flat_rank == 2 and IDX.flat_rank == 1 and HO.flat_rank == 1
    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return
    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row_bytes = (Int(k_dim) // Q4K) * Q4K_BYTES
    var row_base = e * FFN * row_bytes + r * row_bytes
    var g = q4k_row_dot(Xb, WG, 0, row_base, Int(k_dim))
    var u = q4k_row_dot(Xb, WU, 0, row_base, Int(k_dim))
    if lane_id() == 0:
        HO[wid] = rebind[HO.ElementType](g / (Scalar[f32](1) + exp(-g)) * u)


def moe_gate_up_q4k_pack[
    NSEL: Int, FFN: Int,
    XLayout: TensorLayout, ILayout: TensorLayout, HLayout: TensorLayout, out_dt: DType = f32
](
    Xb: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HO: TileTensor[out_dt, HLayout, MutAnyOrigin],
    k_dim: Int32,
    up_offset: Int32,
):
    comptime assert Xb.flat_rank == 2 and IDX.flat_rank == 1 and HO.flat_rank == 1
    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return
    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row_bytes = (Int(k_dim) // Q4K) * Q4K_BYTES
    var row_base = e * FFN * row_bytes + r * row_bytes
    var g = q4k_dot_blocks(Xb, W, 0, row_base, Int(k_dim))
    var u = q4k_dot_blocks(Xb, W, 0, row_base + Int(up_offset), Int(k_dim))
    if lane_id() == 0:
        HO[wid] = rebind[HO.ElementType]((g / (Scalar[f32](1) + exp(-g)) * u).cast[out_dt]())


def moe_gate_up_q4k_zc[
    NSEL: Int, FFN: Int,
    XLayout: TensorLayout, ILayout: TensorLayout, HLayout: TensorLayout, out_dt: DType = f32
](
    Xb: TileTensor[bf16, XLayout, MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HE: TileTensor[i32, ILayout, MutAnyOrigin],
    HG: MutPointer[Scalar[u8], MutAnyOrigin],
    HO: TileTensor[out_dt, HLayout, MutAnyOrigin],
    k_dim: Int32,
    up_offset: Int32,
    h_up_offset: Int32,
):
    comptime assert Xb.flat_rank == 2 and IDX.flat_rank == 1 and HO.flat_rank == 1
    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return
    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row_bytes = (Int(k_dim) // Q4K) * Q4K_BYTES
    var row_base = e * FFN * row_bytes + r * row_bytes
    var he = Int(rebind[Scalar[i32]](HE[j]))
    if he == -2:
        if lane_id() == 0:
            HO[wid] = rebind[HO.ElementType](Scalar[out_dt](0))
        return
    var g: Scalar[f32]
    var u: Scalar[f32]
    if he >= 0:
        var hbase = he * FFN * row_bytes + r * row_bytes
        g = q4k_dot_blocks_fill(Xb, HG, W, 0, hbase, row_base, Int(k_dim))
        u = q4k_dot_blocks_fill(Xb, HG, W, 0, hbase + Int(h_up_offset), row_base + Int(up_offset), Int(k_dim))
    else:
        g = q4k_dot_blocks(Xb, W, 0, row_base, Int(k_dim))
        u = q4k_dot_blocks(Xb, W, 0, row_base + Int(up_offset), Int(k_dim))
    if lane_id() == 0:
        HO[wid] = rebind[HO.ElementType]((g / (Scalar[f32](1) + exp(-g)) * u).cast[out_dt]())


def amar_moe_down_q4k[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    OLayout: TensorLayout
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
):
    comptime assert Hb.flat_rank == 2 and IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var N = Int(n)
    if c >= N:
        return
    var lane = Int(lane_id())
    var out = Scalar[f32](0)
    var row_bytes = (FFN // Q4K) * Q4K_BYTES
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row_base = e * N * row_bytes + c * row_bytes
        var dot = q4k_dot_blocks(Hb, WD, j, row_base, FFN)
        out += rebind[Scalar[f32]](WT[j]) * dot
    if lane == 0:
        O[c] = rebind[O.ElementType](out)


def amar_moe_down_q4k_zc[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    OLayout: TensorLayout
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HE: TileTensor[i32, ILayout, MutAnyOrigin],
    HD: MutPointer[Scalar[u8], MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
):
    comptime assert Hb.flat_rank == 2 and IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var N = Int(n)
    if c >= N:
        return
    var lane = Int(lane_id())
    var out = Scalar[f32](0)
    var row_bytes = (FFN // Q4K) * Q4K_BYTES
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row_base = e * N * row_bytes + c * row_bytes
        var he = Int(rebind[Scalar[i32]](HE[j]))
        if he == -2:
            continue
        var dot: Scalar[f32]
        if he >= 0:
            dot = q4k_dot_blocks_fill(Hb, HD, WD, j, he * N * row_bytes + c * row_bytes, row_base, FFN)
        else:
            dot = q4k_dot_blocks(Hb, WD, j, row_base, FFN)
        out += rebind[Scalar[f32]](WT[j]) * dot
    if lane == 0:
        O[c] = rebind[O.ElementType](out)


def amar_moe_down_q6k[
    NSEL: Int, FFN: Int,
    HLayout: TensorLayout, ILayout: TensorLayout, WLayout: TensorLayout,
    OLayout: TensorLayout
](
    Hb: TileTensor[bf16, HLayout, MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
):
    comptime assert Hb.flat_rank == 2 and IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var N = Int(n)
    if c >= N:
        return
    var out = Scalar[f32](0)
    var row_bytes = (FFN // Q6K) * Q6K_BYTES
    for j in range(NSEL):
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        var row_base = e * N * row_bytes + c * row_bytes
        var dot = q6k_row_dot(Hb, WD, j, row_base, FFN)
        out += rebind[Scalar[f32]](WT[j]) * dot
    if lane_id() == 0:
        O[c] = rebind[O.ElementType](out)



@always_inline
def q4k_q8_visit(
    hdr: SIMD[u8, 16], qb: SIMD[u8, 16], a0: SIMD[i8, 16], a1: SIMD[i8, 16],
    d8_0: Scalar[f32], d8_1: Scalar[f32], pair: Int,
) -> Scalar[f32]:
    var d = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[0]) | (Int(hdr[1]) << 8))))[0].cast[f32]()
    var dm = bitcast[f16, 1](SIMD[u16, 1](UInt16(Int(hdr[2]) | (Int(hdr[3]) << 8))))[0].cast[f32]()
    var g0 = 2 * pair
    var g1 = g0 + 1
    var hw = bitcast[DType.uint32, 4](hdr)
    var p0 = q4k_sm_w(hw, g0)
    var p1 = q4k_sm_w(hw, g1)
    var sc0 = p0[0]
    var mn0 = p0[1]
    var sc1 = p1[0]
    var mn1 = p1[1]
    var lo = bitcast[DType.int32, 4](qb & 0x0F)
    var hi = bitcast[DType.int32, 4](qb & 0xF0)
    var ai0 = bitcast[DType.int32, 4](a0)
    var ai1 = bitcast[DType.int32, 4](a1)
    var ones = Int32(0x01010101)
    var dot0 = Int32(0)
    var dot1 = Int32(0)
    var s0 = Int32(0)
    var s1 = Int32(0)
    comptime for i in range(4):
        dot0 = sdot4(lo[i], ai0[i], dot0, False)
        dot1 = sudot4(False, hi[i], True, ai1[i], dot1, False)
        s0 = sdot4(ones, ai0[i], s0, False)
        s1 = sdot4(ones, ai1[i], s1, False)
    var t0 = d * Scalar[f32](sc0 * Int(dot0)) - dm * Scalar[f32](mn0 * Int(s0))
    dot1 = dot1 >> 4
    var t1 = d * Scalar[f32](sc1 * Int(dot1)) - dm * Scalar[f32](mn1 * Int(s1))
    return fma(d8_0, t0, d8_1 * t1)


@always_inline
def q4k_q8_row_dot[NB: Int](
    Aq: MutPointer[Scalar[i8], MutAnyOrigin],
    As: MutPointer[Scalar[f16], MutAnyOrigin],
    a_base: Int,
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    row_base: Int,
) -> Scalar[f32]:
    comptime NV = (NB + 3) // 4
    var lane = Int(lane_id())
    var b0 = lane // 8
    var sub = lane % 8
    var pair = sub // 2
    var half = (sub % 2) * 16
    var q = Array[SIMD[u8, 16], NV](uninitialized=True)
    var a0 = Array[SIMD[i8, 16], NV](uninitialized=True)
    var a1 = Array[SIMD[i8, 16], NV](uninitialized=True)
    comptime for v in range(NV):
        var b = min(b0 + 4 * v, NB - 1)
        q[v] = W.unsafe_offset(row_base + b * Q4K_BYTES + 16 + pair * 32 + half).load[width=16]()
        var k0 = a_base + b * Q4K + 2 * pair * 32 + half
        a0[v] = Aq.unsafe_offset(k0).load[width=16]()
        a1[v] = Aq.unsafe_offset(k0 + 32).load[width=16]()
    var acc = Scalar[f32](0)
    comptime for v in range(NV):
        var b = b0 + 4 * v
        comptime if NB % 4 != 0:
            if b >= NB:
                continue
        var hdr = W.unsafe_offset(row_base + b * Q4K_BYTES).load[width=16]()
        var sb = (a_base + b * Q4K) // 32 + 2 * pair
        acc += q4k_q8_visit(hdr, q[v], a0[v], a1[v], As[unsafe_offset=sb].cast[f32](), As[unsafe_offset=sb + 1].cast[f32](), pair)
    return warp.sum(acc)


def moe_gate_up_q4k_dot[
    NSEL: Int, FFN: Int, NB: Int,
    ILayout: TensorLayout, HLayout: TensorLayout
](
    Aq: MutPointer[Scalar[i8], MutAnyOrigin],
    As: MutPointer[Scalar[f16], MutAnyOrigin],
    W: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    HO: TileTensor[bf16, HLayout, MutAnyOrigin],
    up_offset: Int32,
):
    comptime assert IDX.flat_rank == 1 and HO.flat_rank == 1
    var wid = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    if wid >= NSEL * FFN:
        return
    var j = wid // FFN
    var r = wid % FFN
    var e = Int(rebind[Scalar[i32]](IDX[j]))
    var row_bytes = NB * Q4K_BYTES
    var row_base = e * FFN * row_bytes + r * row_bytes
    var g = q4k_q8_row_dot[NB](Aq, As, 0, W, row_base)
    var u = q4k_q8_row_dot[NB](Aq, As, 0, W, row_base + Int(up_offset))
    if lane_id() == 0:
        HO[wid] = rebind[HO.ElementType]((g / (Scalar[f32](1) + exp(-g)) * u).cast[bf16]())


@always_inline
def q8_quant_group(
    src: MutPointer[Scalar[bf16], MutAnyOrigin],
    Aq: MutPointer[Scalar[i8], MutAnyOrigin],
    As: MutPointer[Scalar[f16], MutAnyOrigin],
    g: Int,
):
    var lane = Int(lane_id())
    var x = src[unsafe_offset=g * 32 + lane].cast[f32]()
    var wmax = warp.max(abs(x))
    var scale = wmax / Float32(127) if wmax > 0 else Float32(1)
    var v = x / scale
    var q = Int32(v + Float32(0.5)) if v >= 0 else -Int32(-v + Float32(0.5))
    if q > 127:
        q = 127
    if q < -127:
        q = -127
    Aq[unsafe_offset=g * 32 + lane] = Int8(q)
    if lane == 0:
        As[unsafe_offset=g] = scale.cast[f16]()


@always_inline
def moe_down_q4k_dot_row[
    NSEL: Int, FFN: Int, NB: Int, ILayout: TensorLayout, WLayout: TensorLayout
](
    Hq: MutPointer[Scalar[i8], MutAnyOrigin],
    Hs: MutPointer[Scalar[f16], MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    c: Int,
    N: Int,
) -> Scalar[f32]:
    comptime assert IDX.flat_rank == 1 and WT.flat_rank == 1
    comptime assert NB == 2 and NSEL % 2 == 0
    comptime NV = NSEL // 2
    var lane = Int(lane_id())
    var b0 = lane // 8
    var sub = lane % 8
    var pair = sub // 2
    var half = (sub % 2) * 16
    var jsel = b0 // 2
    var b = b0 % 2
    var row_bytes = NB * Q4K_BYTES
    var q = Array[SIMD[u8, 16], NV](uninitialized=True)
    var a0 = Array[SIMD[i8, 16], NV](uninitialized=True)
    var a1 = Array[SIMD[i8, 16], NV](uninitialized=True)
    var bases = Array[Int, NV](uninitialized=True)
    comptime for v in range(NV):
        var j = 2 * v + jsel
        var e = Int(rebind[Scalar[i32]](IDX[j]))
        bases[v] = e * N * row_bytes + c * row_bytes
        q[v] = WD.unsafe_offset(bases[v] + b * Q4K_BYTES + 16 + pair * 32 + half).load[width=16]()
        var k0 = j * FFN + b * Q4K + 2 * pair * 32 + half
        a0[v] = Hq.unsafe_offset(k0).load[width=16]()
        a1[v] = Hq.unsafe_offset(k0 + 32).load[width=16]()
    var part = Array[Scalar[f32], NV](uninitialized=True)
    comptime for v in range(NV):
        var j = 2 * v + jsel
        var hdr = WD.unsafe_offset(bases[v] + b * Q4K_BYTES).load[width=16]()
        var sb = (j * FFN + b * Q4K) // 32 + 2 * pair
        part[v] = q4k_q8_visit(hdr, q[v], a0[v], a1[v], Hs[unsafe_offset=sb].cast[f32](), Hs[unsafe_offset=sb + 1].cast[f32](), pair)
    var out = Scalar[f32](0)
    comptime for j in range(NSEL):
        var mine = part[j // 2] if jsel == j % 2 else Scalar[f32](0)
        var dot = warp.sum(mine)
        out += rebind[Scalar[f32]](WT[j]) * dot
    return out


def amar_moe_down_q4k_dot[
    NSEL: Int, FFN: Int, NB: Int,
    ILayout: TensorLayout, WLayout: TensorLayout, OLayout: TensorLayout
](
    Hq: MutPointer[Scalar[i8], MutAnyOrigin],
    Hs: MutPointer[Scalar[f16], MutAnyOrigin],
    WD: MutPointer[Scalar[u8], MutAnyOrigin],
    IDX: TileTensor[i32, ILayout, MutAnyOrigin],
    WT: TileTensor[f32, WLayout, MutAnyOrigin],
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    n: Int32,
):
    comptime assert IDX.flat_rank == 1 and WT.flat_rank == 1 and O.flat_rank == 1
    var c = Int(block_idx.x) * MOE_WAVES + Int(thread_idx.x) // WARP_SIZE
    var N = Int(n)
    if c >= N:
        return
    var out = moe_down_q4k_dot_row[NSEL, FFN, NB](Hq, Hs, WD, IDX, WT, c, N)
    if lane_id() == 0:
        O[c] = rebind[O.ElementType](out)
