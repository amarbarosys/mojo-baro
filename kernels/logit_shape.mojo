"""Logit shaping stages that run before the fused sampler (lane features items 1 and 2).

amar_logit_add: X[id] += val for a merged sparse list (logit_bias and DRY penalties); val <= ban writes the
sampler's invalid value (NaN, kernels/sample.mojo is_valid).

amar_logit_shape: one workgroup per row, stages in this order: top_n_sigma, typical_p, XTC, dynatemp.
  sigma    mean and population sigma over valid entries in float64; remove x < max - n * sigma (threshold
           rounded to float32).
  typical  p at T = 1 from fixed-point masses (sample.fixed_mass); the key |x - c| with c = logZ - H = E_p[x]
           is the typical-set key |(-log p) - H|; the kept set is the smallest prefix of the order (key
           ascending, ties by lower id) whose mass reaches pmass_target(typical_p). Four 8-bit radix passes on
           the float32 key bits, then one id-ordered pass over the tie group.
  XTC      one uniform from Philox stream 7 (row 0, counter); fires when u < xtc_probability and at least two
           valid tokens have p >= xtc_threshold; removes all of them except the lowest logit (lowest id on ties).
  dynatemp Td = Tmin + (Tmax - Tmin) * (H / log(nvalid))^exponent, floor 0.001; valid entries scaled by T / Td.
S = [max, logZ, H, sigma, nvalid, Td, xtc_fired, 0]; logZ and H are those of the typical stage (0 when it did
not run), nvalid is the count after XTC, Td is 0 when dynatemp did not run.
"""
from max.gpu import block_idx, block_dim, thread_idx, lane_id, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.atomic import Atomic
from std.math import sqrt, tanh
from std.memory import bitcast
from std.utils.numerics import nan
from bexp import exp, log
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from sample import SAMP_THREADS, NWAVE, FMAX, NO_IDX, f32, u32, u64, i32, is_valid, fixed_mass, pmass_target, rng_word, unif, bmax_f32, bsum_u64, bargmax

comptime ADD_THREADS = 256
comptime f64 = DType.float64
comptime MASS_UNIT = 1099511627776.0
comptime TD_FLOOR = Float32(0.001)


def amar_logit_add[
    XLayout: TensorLayout, ILayout: TensorLayout, VLayout: TensorLayout, NLayout: TensorLayout
](
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    Ids: TileTensor[i32, ILayout, MutAnyOrigin],
    Vals: TileTensor[f32, VLayout, MutAnyOrigin],
    Npair: TileTensor[i32, NLayout, MutAnyOrigin],
    n: Int32,
    ban: Float32,
):
    comptime assert X.flat_rank == 2 and Ids.flat_rank == 1 and Vals.flat_rank == 1 and Npair.flat_rank == 1
    var row = Int(block_idx.x)
    var N = Int(n)
    var m = Int(rebind[Scalar[i32]](Npair[0]))
    var cap = Int(Ids.dim[0]())
    if m > cap:
        m = cap
    var i = Int(thread_idx.x)
    while i < m:
        var t = Int(rebind[Scalar[i32]](Ids[i]))
        if t >= 0 and t < N:
            var v = rebind[Scalar[f32]](Vals[i])
            if v <= ban:
                X[row, t] = rebind[X.ElementType](nan[f32]())
            else:
                X[row, t] = rebind[X.ElementType](rebind[Scalar[f32]](X[row, t]) + v)
        i += ADD_THREADS


def amar_logit_softcap[
    XLayout: TensorLayout
](X: TileTensor[f32, XLayout, MutAnyOrigin], n: Int32, cap: Float32):
    comptime assert X.flat_rank == 2
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var v = X.ptr.unsafe_load[width=1](i)
        if is_valid(v):
            X.ptr.unsafe_store[width=1](i, cap * tanh(v / cap))


@always_inline
def bsum_f64[
    RL: TensorLayout
](
    mut red: TileTensor[f64, RL, MutUntrackedOrigin, address_space = AddressSpace.SHARED],
    tid: Int,
    v: Float64,
) -> Float64:
    comptime assert red.flat_rank == 1
    var s = warp.sum(v)
    if lane_id() == 0:
        red[tid // WARP_SIZE] = rebind[red.ElementType](s)
    barrier()
    if tid < WARP_SIZE:
        var x: Float64 = 0
        if tid < NWAVE:
            x = rebind[Scalar[f64]](red[tid])
        var t = warp.sum(x)
        if tid == 0:
            red[NWAVE] = rebind[red.ElementType](t)
    barrier()
    var r = rebind[Scalar[f64]](red[NWAVE])
    barrier()
    return r


@always_inline
def row_stats[
    XL: TensorLayout, FL: TensorLayout, UL: TensorLayout, DL: TensorLayout
](
    X: TileTensor[f32, XL, MutAnyOrigin],
    mut redf: TileTensor[f32, FL, MutUntrackedOrigin, address_space = AddressSpace.SHARED],
    mut redu: TileTensor[u64, UL, MutUntrackedOrigin, address_space = AddressSpace.SHARED],
    mut redd: TileTensor[f64, DL, MutUntrackedOrigin, address_space = AddressSpace.SHARED],
    base: Int,
    N: Int,
    tid: Int,
) -> Tuple[Float32, UInt64, Float64, UInt64, Float64]:
    var m = -FMAX
    var cnt: UInt64 = 0
    var i = tid
    while i < N:
        var v = X.ptr.unsafe_load[width=1](base + i)
        if is_valid(v):
            m = max(m, v)
            cnt += 1
        i += SAMP_THREADS
    var mx = bmax_f32(redf, tid, m)
    var nv = bsum_u64(redu, tid, cnt)
    var zt: UInt64 = 0
    var st: Float64 = 0
    var zq: Float64 = 0
    i = tid
    while i < N:
        var v = X.ptr.unsafe_load[width=1](base + i)
        if is_valid(v):
            zt += fixed_mass(v, mx)
            var e = Float64(exp(v - mx))
            zq += e
            st += e * Float64(v - mx)
        i += SAMP_THREADS
    var z = bsum_u64(redu, tid, zt)
    var s1 = bsum_f64(redd, tid, st)
    var zf = bsum_f64(redd, tid, zq)
    return (mx, z, s1, nv, zf)


@always_inline
def log_sum(zf: Float64) -> Float64:
    var d = zf - 1.0
    if d < 0.125:
        var r: Float64 = 0
        for k in range(12, 0, -1):
            r = Float64(1) / Float64(k) - d * r
        return d * r
    return Float64(log(Float32(zf)))


@always_inline
def entropy_of(zf: Float64, s1: Float64) -> Float64:
    return log_sum(zf) - s1 / zf


def amar_logit_shape[
    XLayout: TensorLayout, SLayout: TensorLayout
](
    X: TileTensor[f32, XLayout, MutAnyOrigin],
    S: TileTensor[f32, SLayout, MutAnyOrigin],
    n: Int32,
    top_n_sigma: Float32,
    typical_p: Float32,
    xtc_probability: Float32,
    xtc_threshold: Float32,
    dyn_range: Float32,
    dyn_exponent: Float32,
    temperature: Float32,
    seed: UInt64,
    counter: UInt64,
):
    comptime assert X.flat_rank == 2 and S.flat_rank == 1
    var N = Int(n)
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var base = row * Int(X.dim[1]())
    var sbase = row * 8
    var redf = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[SAMP_THREADS]())
    var redi = stack_allocation[i32, address_space = AddressSpace.SHARED](row_major[SAMP_THREADS]())
    var redu = stack_allocation[u64, address_space = AddressSpace.SHARED](row_major[SAMP_THREADS]())
    var redd = stack_allocation[f64, address_space = AddressSpace.SHARED](row_major[NWAVE + 1]())
    var hist = stack_allocation[u64, address_space = AddressSpace.SHARED](row_major[256]())
    var st = stack_allocation[u64, address_space = AddressSpace.SHARED](row_major[8]())
    var o_max: Float32 = 0
    var o_lz: Float32 = 0
    var o_h: Float32 = 0
    var o_sigma: Float32 = 0
    var o_nv: Float32 = 0
    var o_td: Float32 = 0
    var o_xtc: Float32 = 0

    if top_n_sigma > 0:
        var m = -FMAX
        var cnt: UInt64 = 0
        var sx: Float64 = 0
        var i = tid
        while i < N:
            var v = X.ptr.unsafe_load[width=1](base + i)
            if is_valid(v):
                m = max(m, v)
                cnt += 1
                sx += Float64(v)
            i += SAMP_THREADS
        var mx = bmax_f32(redf, tid, m)
        var nv = bsum_u64(redu, tid, cnt)
        var tot = bsum_f64(redd, tid, sx)
        if nv > 0:
            var mean = tot / Float64(nv)
            var sq: Float64 = 0
            i = tid
            while i < N:
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v):
                    var d = Float64(v) - mean
                    sq += d * d
                i += SAMP_THREADS
            var sv = bsum_f64(redd, tid, sq)
            var sigma = sqrt(sv / Float64(nv))
            var thr = Float32(Float64(mx) - Float64(top_n_sigma) * sigma)
            i = tid
            while i < N:
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v) and v < thr:
                    X.ptr.unsafe_store[width=1](base + i, nan[f32]())
                i += SAMP_THREADS
            o_max = mx
            o_sigma = Float32(sigma)
        barrier()

    if typical_p < 1:
        var stt = row_stats(X, redf, redu, redd, base, N, tid)
        var mx = stt[0]
        var z = stt[1]
        if stt[3] > 0:
            var h = entropy_of(stt[4], stt[2])
            var c = Float32(Float64(mx) + stt[2] / stt[4])
            o_max = mx
            o_lz = Float32(Float64(mx) + log_sum(stt[4]))
            o_h = Float32(h)
            var need = pmass_target(typical_p, z)
            var prefix: UInt32 = 0
            var pmask: UInt32 = 0
            for d in range(4):
                var sh = UInt32(24 - 8 * d)
                if tid < 256:
                    hist[tid] = 0
                barrier()
                var i = tid
                while i < N:
                    var v = X.ptr.unsafe_load[width=1](base + i)
                    if is_valid(v):
                        var k = bitcast[u32, 1](abs(v - c))
                        if (k & pmask) == prefix:
                            _ = Atomic.fetch_add(hist.ptr.unsafe_offset(Int((k >> sh) & 255)), fixed_mass(v, mx))
                    i += SAMP_THREADS
                barrier()
                if tid == 0:
                    var acc: UInt64 = 0
                    var sel = 255
                    for b in range(256):
                        var hb = rebind[Scalar[u64]](hist[b])
                        if acc + hb >= need:
                            sel = b
                            break
                        acc += hb
                    st[0] = rebind[st.ElementType]((prefix | (UInt32(sel) << sh)).cast[u64]())
                    st[1] = rebind[st.ElementType](need - acc)
                barrier()
                prefix = rebind[Scalar[u64]](st[0]).cast[u32]()
                need = rebind[Scalar[u64]](st[1])
                pmask |= UInt32(255) << sh
                barrier()
            var chunk = (N + SAMP_THREADS - 1) // SAMP_THREADS
            var lo = tid * chunk
            var hi = min(lo + chunk, N)
            var ts: UInt64 = 0
            for i in range(lo, hi):
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v) and bitcast[u32, 1](abs(v - c)) == prefix:
                    ts += fixed_mass(v, mx)
            redu[tid] = rebind[redu.ElementType](ts)
            barrier()
            if tid == 0:
                var acc: UInt64 = 0
                var tc = SAMP_THREADS
                for t in range(SAMP_THREADS):
                    var tv = rebind[Scalar[u64]](redu[t])
                    if acc + tv >= need:
                        tc = t
                        break
                    acc += tv
                st[2] = UInt64(tc)
                st[3] = need - acc
                st[4] = UInt64(N)
            barrier()
            if tid == Int(rebind[Scalar[u64]](st[2])):
                var acc: UInt64 = 0
                var need_in = rebind[Scalar[u64]](st[3])
                for i in range(lo, hi):
                    var v = X.ptr.unsafe_load[width=1](base + i)
                    if is_valid(v) and bitcast[u32, 1](abs(v - c)) == prefix:
                        acc += fixed_mass(v, mx)
                        if acc >= need_in:
                            st[4] = UInt64(i)
                            break
            barrier()
            var tstar = Int(rebind[Scalar[u64]](st[4]))
            var i = tid
            while i < N:
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v):
                    var k = bitcast[u32, 1](abs(v - c))
                    if not (k < prefix or (k == prefix and i <= tstar)):
                        X.ptr.unsafe_store[width=1](base + i, nan[f32]())
                i += SAMP_THREADS
            barrier()

    if xtc_probability > 0:
        var u = unif(rng_word(seed, counter, 0, 7, 0))
        if u < xtc_probability:
            var stt = row_stats(X, redf, redu, redd, base, N, tid)
            var mx = stt[0]
            var thr = Float64(xtc_threshold) * Float64(stt[1])
            var nq: UInt64 = 0
            var i = tid
            while i < N:
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v) and Float64(fixed_mass(v, mx)) >= thr:
                    nq += 1
                i += SAMP_THREADS
            var nqt = bsum_u64(redu, tid, nq)
            if nqt >= 2:
                var bv = -FMAX
                var bi = NO_IDX
                i = tid
                while i < N:
                    var v = X.ptr.unsafe_load[width=1](base + i)
                    if is_valid(v) and Float64(fixed_mass(v, mx)) >= thr and -v > bv:
                        bv = -v
                        bi = Int32(i)
                    i += SAMP_THREADS
                var keep = bargmax(redf, redi, tid, bv, bi)
                i = tid
                while i < N:
                    var v = X.ptr.unsafe_load[width=1](base + i)
                    if is_valid(v) and Float64(fixed_mass(v, mx)) >= thr and Int32(i) != keep:
                        X.ptr.unsafe_store[width=1](base + i, nan[f32]())
                    i += SAMP_THREADS
                o_xtc = 1
            barrier()

    if dyn_range > 0 and temperature > 0:
        var stt = row_stats(X, redf, redu, redd, base, N, tid)
        var nv = stt[3]
        if nv > 0:
            var ratio: Float32 = 0
            if nv > 1:
                var h2 = entropy_of(stt[4], stt[2])
                ratio = Float32(h2 / Float64(log(Float32(nv))))
                ratio = min(max(ratio, Float32(0)), Float32(1))
            var pw = ratio
            if dyn_exponent != 1:
                pw = exp(dyn_exponent * log(ratio)) if ratio > 0 else Float32(0)
            var tmin = max(Float32(0), temperature - dyn_range)
            var td = max(tmin + (temperature + dyn_range - tmin) * pw, TD_FLOOR)
            var scale = temperature / td
            var i = tid
            while i < N:
                var v = X.ptr.unsafe_load[width=1](base + i)
                if is_valid(v):
                    X.ptr.unsafe_store[width=1](base + i, v * scale)
                i += SAMP_THREADS
            o_td = td
            o_nv = Float32(nv)
        barrier()

    if o_nv == 0 and (xtc_probability > 0 or typical_p < 1):
        var cnt: UInt64 = 0
        var i = tid
        while i < N:
            if is_valid(X.ptr.unsafe_load[width=1](base + i)):
                cnt += 1
            i += SAMP_THREADS
        o_nv = Float32(bsum_u64(redu, tid, cnt))
    if tid == 0:
        S[sbase] = rebind[S.ElementType](o_max)
        S[sbase + 1] = rebind[S.ElementType](o_lz)
        S[sbase + 2] = rebind[S.ElementType](o_h)
        S[sbase + 3] = rebind[S.ElementType](o_sigma)
        S[sbase + 4] = rebind[S.ElementType](o_nv)
        S[sbase + 5] = rebind[S.ElementType](o_td)
        S[sbase + 6] = rebind[S.ElementType](o_xtc)
        S[sbase + 7] = rebind[S.ElementType](Float32(0))
