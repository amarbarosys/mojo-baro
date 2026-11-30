from max.gpu import block_idx, block_dim, thread_idx
from bexp import exp, log
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from max.gpu.memory import AddressSpace
from sample import SAMP_THREADS, NWAVE, FMAX, bmax_f32, bsum_f32, f32

comptime FUSE_MAX = 8
comptime i32 = DType.int32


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
