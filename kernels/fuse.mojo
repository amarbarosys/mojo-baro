from max.gpu import block_idx, block_dim, thread_idx
from bexp import exp, log
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from max.gpu.memory import AddressSpace
from std.math import cos, sqrt
from std.sys import get_defined_int
from max.gpu.sync import barrier
from sample import SAMP_THREADS, NWAVE, FMAX, NO_IDX, bmax_f32, bsum_f32, bargmax, rng_word, unif, f32

comptime FUSE_MAX = 8
comptime i32 = DType.int32
comptime u64 = DType.uint64
comptime PSV_MUTANT = get_defined_int["FUSE_PSV_MUTANT", 0]()
comptime PSV_STREAM = 8
comptime TWO_PI = Float32(6.283185307179586)


@always_inline
def finite(v: Float32) -> Bool:
    return v <= FMAX and v >= -FMAX


def amar_fuse_stats[
    XLayout: TensorLayout, SLayout: TensorLayout
](X: TileTensor[f32, XLayout, MutAnyOrigin], S: TileTensor[f32, SLayout, MutAnyOrigin], rows: SIMD[i32, FUSE_MAX], n: Int32):
    comptime assert X.flat_rank == 2 and S.flat_rank == 1
    var N = Int(n)
    var j = Int(block_idx.x)
    var base = Int(rows[j]) * Int(X.dim[1]())
    var tid = Int(thread_idx.x)
    var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[NWAVE + 1]())
    var m = -FMAX
    var i = tid
    while i < N:
        var v = X.ptr.unsafe_load[width=1](base + i)
        if finite(v) and v > m:
            m = v
        i += SAMP_THREADS
    var mx = bmax_f32(red, tid, m)
    var s: Float32 = 0
    var sx: Float32 = 0
    i = tid
    while i < N:
        var v = X.ptr.unsafe_load[width=1](base + i)
        if finite(v):
            var e = exp(v - mx)
            s += e
            sx += e * (v - mx)
        i += SAMP_THREADS
    var z = bsum_f32(red, tid, s)
    var zx = bsum_f32(red, tid, sx)
    if tid == 0:
        var lz = log(z)
        S[3 * j] = rebind[S.ElementType](mx + lz)
        S[3 * j + 1] = rebind[S.ElementType](mx)
        S[3 * j + 2] = rebind[S.ElementType](lz - zx / z)


def amar_fuse_rows[
    XLayout: TensorLayout, SLayout: TensorLayout
](
    X: TileTensor[f32, XLayout, MutAnyOrigin], S: TileTensor[f32, SLayout, MutAnyOrigin], rows: SIMD[i32, FUSE_MAX],
    wts: SIMD[f32, FUSE_MAX], k: Int32, n: Int32, mode: Int32, alpha: Float32, beta: Float32,
):
    comptime assert X.flat_rank == 2 and S.flat_rank == 1
    var N = Int(n)
    var K = Int(k)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= N:
        return
    var stride = Int(X.dim[1]())
    var w = wts
    if mode == 1:
        var lv = log(Float32(N))
        var t: Float32 = 0
        for j in range(K):
            w[j] = wts[j] * max(Float32(1) - rebind[Scalar[f32]](S[3 * j + 2]) / lv, Float32(0))
            t += w[j]
        for j in range(K):
            w[j] = w[j] / t if t > 0 else wts[j]
    elif mode == 2:
        var b = 0
        for j in range(1, K):
            if rebind[Scalar[f32]](S[3 * j + 2]) < rebind[Scalar[f32]](S[3 * b + 2]):
                b = j
        for j in range(K):
            w[j] = Float32(1) if j == b else Float32(0)
    elif mode == 3:
        w[0] = Float32(1)
        for j in range(1, K):
            w[j] = -alpha * wts[j]
    var acc: Float32 = 0
    var ok = True
    for j in range(K):
        var v = X.ptr.unsafe_load[width=1](Int(rows[j]) * stride + i)
        if not finite(v):
            ok = False
        elif w[j] != 0:
            acc += w[j] * (v - rebind[Scalar[f32]](S[3 * j]))
    if mode == 3:
        var v0 = X.ptr.unsafe_load[width=1](Int(rows[0]) * stride + i)
        if finite(v0) and v0 - rebind[Scalar[f32]](S[1]) < log(beta):
            ok = False
    X.ptr.unsafe_store[width=1](Int(rows[0]) * stride + i, acc if ok else -FMAX)


@always_inline
def psv_z(seed: UInt64, i: Int) -> Float32:
    var t = i
    comptime if PSV_MUTANT == 1:
        t = i + 1
    var u1 = unif(rng_word(seed, UInt64(0), 0, PSV_STREAM, t))
    var u2 = unif(rng_word(seed, UInt64(0), 0, PSV_STREAM + 1, t))
    return sqrt(Float32(-2.0) * log(u1)) * cos(TWO_PI * u2)


def amar_fuse_bias[
    XLayout: TensorLayout
](X: TileTensor[f32, XLayout, MutAnyOrigin], rows: SIMD[i32, FUSE_MAX], scales: SIMD[f32, FUSE_MAX], seeds: SIMD[u64, FUSE_MAX], n: Int32):
    comptime assert X.flat_rank == 2
    var j = Int(block_idx.y)
    var s = scales[j]
    if s == 0:
        return
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var p = Int(rows[j]) * Int(X.dim[1]()) + i
    var v = X.ptr.unsafe_load[width=1](p)
    if finite(v):
        var b = s * psv_z(seeds[j], i)
        comptime if PSV_MUTANT == 3:
            X.ptr.unsafe_store[width=1](p, v - b)
        else:
            X.ptr.unsafe_store[width=1](p, v + b)


def amar_fuse_vote[
    XLayout: TensorLayout, SLayout: TensorLayout
](X: TileTensor[f32, XLayout, MutAnyOrigin], S: TileTensor[f32, SLayout, MutAnyOrigin], rows: SIMD[i32, FUSE_MAX], k: Int32, n: Int32):
    comptime assert X.flat_rank == 2 and S.flat_rank == 1
    var N = Int(n)
    var K = Int(k)
    var tid = Int(thread_idx.x)
    var stride = Int(X.dim[1]())
    var redf = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[SAMP_THREADS]())
    var redi = stack_allocation[i32, address_space = AddressSpace.SHARED](row_major[SAMP_THREADS]())
    var win = stack_allocation[i32, address_space = AddressSpace.SHARED](row_major[FUSE_MAX + 1]())
    for j in range(K):
        var base = Int(rows[j]) * stride
        var bv = -FMAX
        var bi = NO_IDX
        var i = tid
        while i < N:
            var v = X.ptr.unsafe_load[width=1](base + i)
            if finite(v) and v > bv:
                bv = v
                bi = Int32(i)
            i += SAMP_THREADS
        var a = bargmax(redf, redi, tid, bv, bi)
        if tid == 0:
            win[j] = rebind[win.ElementType](a)
        barrier()
    if tid == 0:
        var best_c = -1
        var best_votes = 0
        var best_lp = -FMAX
        for a in range(K):
            var c = Int(rebind[Scalar[i32]](win[a]))
            if c < 0 or c >= N:
                continue
            var votes = 0
            var lp: Float32 = 0
            for j in range(K):
                if Int(rebind[Scalar[i32]](win[j])) == c:
                    votes += 1
                var v = X.ptr.unsafe_load[width=1](Int(rows[j]) * stride + c)
                if finite(v):
                    lp += v - rebind[Scalar[f32]](S[3 * j])
                else:
                    lp += -FMAX
            var better = votes > best_votes
            if votes == best_votes and best_c >= 0:
                comptime if PSV_MUTANT == 2:
                    better = lp < best_lp or (lp == best_lp and c < best_c)
                else:
                    better = lp > best_lp or (lp == best_lp and c < best_c)
            if better:
                best_c = c
                best_votes = votes
                best_lp = lp
        win[FUSE_MAX] = rebind[win.ElementType](Int32(best_c))
    barrier()
    var w = Int(rebind[Scalar[i32]](win[FUSE_MAX]))
    var b0 = Int(rows[0]) * stride
    var i = tid
    while i < N:
        X.ptr.unsafe_store[width=1](b0 + i, Float32(0) if i == w else -FMAX)
        i += SAMP_THREADS
