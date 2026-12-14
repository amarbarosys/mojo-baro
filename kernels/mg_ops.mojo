"""Decode kernels for muse-glimmer (serve/muse_glimmer.mojo): K-quant embedding lookup, NORM RoPE,
sigmoid gate multiply, logit scaling, KV copy, and GQA sliding/full decode attention.
"""
from max.gpu import block_idx, block_dim, thread_idx, lane_id, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import cos, sin, fma, sqrt, tanh
from std.sys import is_defined
comptime ATTN_SEQ = is_defined["BARO_ATTN_SEQ_DEF"]()
comptime ATTN_TILE = is_defined["BARO_ATTN_TILE_DEF"]()
from bexp import exp
from layout import row_major, stack_allocation
from gemv_kq import kq_bytes, kq_lane16
from q4x_kernels import UP
from dattn import dkv_tab_off, NEG

comptime f32 = DType.float32
comptime ATTN_2PASS = is_defined["BARO_ATTN_2PASS_DEF"]()
comptime KVQ8 = is_defined["BARO_KVQ8_DEF"]()
comptime KVDT = DType.int8 if KVQ8 else DType.float32
comptime KVP = Pointer[Scalar[KVDT], MutAnyOrigin]

comptime F32P = Pointer[Float32, MutAnyOrigin]
comptime I32P = Pointer[Int32, MutAnyOrigin]
comptime MG_NT = 256


def mg_embed_kq[GT: Int](tab: UP, toks: I32P, pos: Int32, dst: F32P, h_dim: Int32):
    """Dequantize row toks[pos] of K-quant token_embd [vocab, H] into dst[0..H].
    Launch with grid=1, block=256 (or grid=ceildiv(H//16, 256), block=256): each thread processes 16-elem slices."""
    var H = Int(h_dim)
    var tok = Int(toks[unsafe_offset=Int(pos)])
    var row_bytes = (H // 256) * kq_bytes[GT]()
    var base_row = tok * row_bytes
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nb = H // 256
    var total_slices = nb * 16
    if idx >= total_slices:
        return
    var b = idx // 16
    var s = idx % 16
    var r = kq_lane16[GT](tab, base_row + b * kq_bytes[GT](), s)
    var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
    dst.unsafe_offset(b * 256 + r[3]).unsafe_store[width=16](v)


def mg_rope_norm(x: F32P, dst: F32P, hd: Int32, pos: Int32, base: Float32):
    """Interleaved (NORM) RoPE over whole heads: block r = head r, thread j rotates (2j, 2j+1)."""
    var H = Int(hd)
    var half = H // 2
    var r = Int(block_idx.x)
    var j = Int(thread_idx.x)
    if j >= half:
        return
    var theta = Float32(Int(pos)) * (base ** (Float32(-2 * j) / Float32(H)))
    var c = cos(theta)
    var s = sin(theta)
    var i0 = r * H + 2 * j
    var x0 = x[unsafe_offset=i0]
    var x1 = x[unsafe_offset=i0 + 1]
    dst[unsafe_offset=i0] = x0 * c - x1 * s
    dst[unsafe_offset=i0 + 1] = x0 * s + x1 * c


def mg_kv_write[HD: Int, NKVH: Int, NAT: Int, NX: Int](
    kb: F32P, vb: F32P, Kc: KVP, Vc: KVP, Ksc: F32P, Vsc: F32P, tab: I32P, pos: Int32, slot: Int32
):
    var kvh = Int(block_idx.x)
    var d = Int(thread_idx.x)
    var dst = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, Int(pos), Int(slot), kvh) + d
    comptime if KVQ8:
        var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT // WARP_SIZE]())
        var xv = kb[unsafe_offset=kvh * HD + d]
        var yv = vb[unsafe_offset=kvh * HD + d]
        var ax = warp.max(xv if xv >= Float32(0) else -xv)
        var ay = warp.max(yv if yv >= Float32(0) else -yv)
        var lane = d % WARP_SIZE
        var wave = d // WARP_SIZE
        if lane == 0:
            red[wave] = ax
        barrier()
        var amax_x = Float32(0)
        comptime for w in range(HD // WARP_SIZE):
            amax_x = max(amax_x, rebind[Float32](red[w]))
        if lane == 0:
            red[wave] = ay
        barrier()
        var amax_y = Float32(0)
        comptime for w in range(HD // WARP_SIZE):
            amax_y = max(amax_y, rebind[Float32](red[w]))
        var sx = amax_x / Float32(127)
        var sy = amax_y / Float32(127)
        var qx = Scalar[KVDT](0)
        var qy = Scalar[KVDT](0)
        if sx != Float32(0):
            var qf = xv / sx
            var qi = Int(qf + Float32(0.5)) if qf >= Float32(0) else Int(qf - Float32(0.5))
            if qi > 127: qi = 127
            if qi < -127: qi = -127
            qx = rebind[Scalar[KVDT]](Scalar[DType.int8](qi))
        if sy != Float32(0):
            var qf = yv / sy
            var qi = Int(qf + Float32(0.5)) if qf >= Float32(0) else Int(qf - Float32(0.5))
            if qi > 127: qi = 127
            if qi < -127: qi = -127
            qy = rebind[Scalar[KVDT]](Scalar[DType.int8](qi))
        Kc[unsafe_offset=dst] = qx
        Vc[unsafe_offset=dst] = qy
        if d == 0:
            var si = ((Int(slot) * NX) + Int(pos)) * NKVH + kvh
            Ksc[unsafe_offset=si] = sx
            Vsc[unsafe_offset=si] = sy
    else:
        Kc[unsafe_offset=dst] = rebind[Scalar[KVDT]](kb[unsafe_offset=kvh * HD + d])
        Vc[unsafe_offset=dst] = rebind[Scalar[KVDT]](vb[unsafe_offset=kvh * HD + d])


def mg_gate_mul(attn_out: F32P, gate: F32P, n: Int32):
    """attn_out[i] *= sigmoid(gate[i])."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var g = gate[unsafe_offset=i]
        attn_out[unsafe_offset=i] = attn_out[unsafe_offset=i] * (Float32(1) / (Float32(1) + exp(-g)))


def mg_scale_softcap(x: F32P, n: Int32, sc: Float32, cap: Float32):
    """Fused x[i] = cap * tanh((x[i] * sc) / cap)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var v = x[unsafe_offset=i] * sc
        x[unsafe_offset=i] = cap * tanh(v / cap)


def mg_attn_decode[
    HD: Int, NQH: Int, NKVH: Int, WINDOW: Int, NAT: Int, NX: Int
](
    Q: F32P,
    Kc: KVP,
    Vc: KVP,
    O: F32P,
    Ksc: F32P,
    Vsc: F32P,
    tab: I32P,
    t_len: Int32,
    slot: Int32,
):
    comptime if ATTN_2PASS:
        # Two-pass softmax probe (ggml order): global max, then sumexp, then weighted sum.
        # Self-contained: declares its own locals, writes O, returns. Decode path only.
        var h = Int(block_idx.x)
        var kvh = h // (NQH // NKVH)
        var tid = Int(thread_idx.x)
        var wave = tid // WARP_SIZE
        var lane = tid % WARP_SIZE
        var T = Int(t_len)
        var t_start = 0 if WINDOW == 0 else max(0, T - WINDOW)
        var scale = Float32(1) / sqrt(Float32(HD))
        var qs = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[HD]())
        var scores = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT]())
        var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT // WARP_SIZE]())
        if tid < HD:
            qs[tid] = Q[unsafe_offset=h * HD + tid]
        barrier()
        var m_run = NEG
        var t0 = t_start
        while t0 < T:
            var n = min(MG_NT, T - t0)
            var s = NEG
            if tid < n:
                var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + tid, Int(slot), kvh)
                var ksc = Float32(1)
                comptime if KVQ8:
                    ksc = Ksc[unsafe_offset=((Int(slot) * NX) + t0 + tid) * NKVH + kvh]
                var acc = SIMD[f32, 8](0)
                comptime for d in range(0, HD, 8):
                    var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](d))
                    var kv = Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]() * ksc
                    acc = fma(qv, kv, acc)
                s = acc.reduce_add() * scale
            var wmax = warp.max(s)
            if lane == 0:
                red[wave] = wmax
            barrier()
            var m_blk = NEG
            comptime for w in range(MG_NT // WARP_SIZE):
                m_blk = max(m_blk, rebind[Float32](red[w]))
            m_run = max(m_run, m_blk)
            t0 += MG_NT
        var l_run = Float32(0)
        t0 = t_start
        while t0 < T:
            var n = min(MG_NT, T - t0)
            var s = NEG
            if tid < n:
                var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + tid, Int(slot), kvh)
                var ksc = Float32(1)
                comptime if KVQ8:
                    ksc = Ksc[unsafe_offset=((Int(slot) * NX) + t0 + tid) * NKVH + kvh]
                var acc = SIMD[f32, 8](0)
                comptime for d in range(0, HD, 8):
                    var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](d))
                    var kv = Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]() * ksc
                    acc = fma(qv, kv, acc)
                s = acc.reduce_add() * scale
            var e = Float32(0) if tid >= n else exp(s - m_run)
            var wsum = warp.sum(e)
            if lane == 0:
                red[wave] = wsum
            barrier()
            var csum = Float32(0)
            comptime for w in range(MG_NT // WARP_SIZE):
                csum += rebind[Float32](red[w])
            l_run += csum
            t0 += MG_NT
        var o = Float32(0)
        t0 = t_start
        while t0 < T:
            var n = min(MG_NT, T - t0)
            var s = NEG
            if tid < n:
                var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + tid, Int(slot), kvh)
                var ksc = Float32(1)
                comptime if KVQ8:
                    ksc = Ksc[unsafe_offset=((Int(slot) * NX) + t0 + tid) * NKVH + kvh]
                var acc = SIMD[f32, 8](0)
                comptime for d in range(0, HD, 8):
                    var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](d))
                    var kv = Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]() * ksc
                    acc = fma(qv, kv, acc)
                s = acc.reduce_add() * scale
            scores[tid] = Float32(0) if tid >= n else exp(s - m_run)
            barrier()
            if tid < HD:
                for j in range(n):
                    var vb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + j, Int(slot), kvh)
                    var vsc = Float32(1)
                    comptime if KVQ8:
                        vsc = Vsc[unsafe_offset=((Int(slot) * NX) + t0 + j) * NKVH + kvh]
                    o = fma(scores[j], Vc[unsafe_offset=vb + tid].cast[DType.float32]() * vsc, o)
            barrier()
            t0 += MG_NT
        if tid < HD:
            O[unsafe_offset=h * HD + tid] = o / l_run
        return

    """Exact online-softmax GQA decode: grid=(NQH, 1), block=(256, 1).
    Each block computes 1 query head h attending to kvh = h // (NQH // NKVH) over [t_start, t_len)."""
    var h = Int(block_idx.x)
    var kvh = h // (NQH // NKVH)
    var tid = Int(thread_idx.x)
    var wave = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var T = Int(t_len)
    var t_start = 0 if WINDOW == 0 else max(0, T - WINDOW)
    var scale = Float32(1) / sqrt(Float32(HD))

    var qs = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[HD]())
    var scores = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT]())
    var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT // WARP_SIZE]())

    if tid < HD:
        qs[tid] = Q[unsafe_offset=h * HD + tid]
    barrier()

    var m_run = NEG
    var l_run = Float32(0)
    var o = Float32(0)

    var t0 = t_start
    while t0 < T:
        var n = min(MG_NT, T - t0)
        var s = NEG
        if tid < n:
            var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + tid, Int(slot), kvh)
            var ksc = Float32(1)
            comptime if KVQ8:
                ksc = Ksc[unsafe_offset=((Int(slot) * NX) + t0 + tid) * NKVH + kvh]
            comptime if ATTN_SEQ:
                var accs = Float32(0)
                for d in range(HD):
                    accs = fma(qs.ptr.unsafe_load[width=1](d), Kc.unsafe_load[width=1](kb + d).cast[DType.float32]() * ksc, accs)
                s = accs * scale
            else:
                var acc = SIMD[f32, 8](0)
                comptime for d in range(0, HD, 8):
                    var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](d))
                    var kv = Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]() * ksc
                    acc = fma(qv, kv, acc)
                s = acc.reduce_add() * scale
        var wmax = warp.max(s)
        if lane == 0:
            red[wave] = wmax
        barrier()
        var m_blk = NEG
        comptime for w in range(MG_NT // WARP_SIZE):
            m_blk = max(m_blk, rebind[Float32](red[w]))
        var m_new = max(m_run, m_blk)
        var alpha = exp(m_run - m_new)
        var e = Float32(0) if tid >= n else exp(s - m_new)
        scores[tid] = e
        var wsum = warp.sum(e)
        if lane == 0:
            red[wave] = wsum
        barrier()
        var csum = Float32(0)
        comptime for w in range(MG_NT // WARP_SIZE):
            csum += rebind[Float32](red[w])
        l_run = l_run * alpha + csum
        m_run = m_new
        o = o * alpha
        if tid < HD:
            for j in range(n):
                var vb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + j, Int(slot), kvh)
                var vsc = Float32(1)
                comptime if KVQ8:
                    vsc = Vsc[unsafe_offset=((Int(slot) * NX) + t0 + j) * NKVH + kvh]
                o = fma(rebind[Float32](scores[j]), Vc[unsafe_offset=vb + tid].cast[DType.float32]() * vsc, o)
        barrier()
        t0 += MG_NT

    if tid < HD:
        O[unsafe_offset=h * HD + tid] = o / l_run


def mg_embed_kq_batch[GT: Int](tab: UP, toks: I32P, pos0: Int32, dst: F32P, h_dim: Int32):
    """Dequantize m tokens starting at pos0 into dst[r * H ..]. Grid=(ceildiv(nb*16, MG_NT), m), Block=MG_NT."""
    var H = Int(h_dim)
    var r_idx = Int(block_idx.y)
    var tok = Int(toks[unsafe_offset=Int(pos0) + r_idx])
    var row_bytes = (H // 256) * kq_bytes[GT]()
    var base_row = tok * row_bytes
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nb = H // 256
    if idx >= nb * 16:
        return
    var b = idx // 16
    var s = idx % 16
    var r = kq_lane16[GT](tab, base_row + b * kq_bytes[GT](), s)
    var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
    dst.unsafe_offset(r_idx * H + b * 256 + r[3]).unsafe_store[width=16](v)


def mg_rope_norm_batch(x: F32P, dst: F32P, n_heads: Int32, hd: Int32, pos0: Int32, base: Float32):
    """Batched NORM RoPE: Grid=(n_heads, m), Block=hd//2."""
    var H = Int(hd)
    var half = H // 2
    var h = Int(block_idx.x)
    var m_idx = Int(block_idx.y)
    var j = Int(thread_idx.x)
    if j >= half:
        return
    var pos = Float32(Int(pos0) + m_idx)
    var theta = pos * (base ** (Float32(-2 * j) / Float32(H)))
    var c = cos(theta)
    var s = sin(theta)
    var i0 = (m_idx * Int(n_heads) + h) * H + 2 * j
    var x0 = x[unsafe_offset=i0]
    var x1 = x[unsafe_offset=i0 + 1]
    dst[unsafe_offset=i0] = x0 * c - x1 * s
    dst[unsafe_offset=i0 + 1] = x0 * s + x1 * c


def mg_kv_write_batch[HD: Int, NKVH: Int, NAT: Int, NX: Int](
    kb: F32P, vb: F32P, Kc: KVP, Vc: KVP, Ksc: F32P, Vsc: F32P, tab: I32P, pos0: Int32, slot: Int32
):
    var kvh = Int(block_idx.x)
    var m_idx = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var p = Int(pos0) + m_idx
    var dst = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, p, Int(slot), kvh) + d
    var src = (m_idx * NKVH + kvh) * HD + d
    comptime if KVQ8:
        var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT // WARP_SIZE]())
        var xv = kb[unsafe_offset=src]
        var yv = vb[unsafe_offset=src]
        var ax = warp.max(xv if xv >= Float32(0) else -xv)
        var ay = warp.max(yv if yv >= Float32(0) else -yv)
        var lane = d % WARP_SIZE
        var wave = d // WARP_SIZE
        if lane == 0:
            red[wave] = ax
        barrier()
        var amax_x = Float32(0)
        comptime for w in range(HD // WARP_SIZE):
            amax_x = max(amax_x, rebind[Float32](red[w]))
        if lane == 0:
            red[wave] = ay
        barrier()
        var amax_y = Float32(0)
        comptime for w in range(HD // WARP_SIZE):
            amax_y = max(amax_y, rebind[Float32](red[w]))
        var sx = amax_x / Float32(127)
        var sy = amax_y / Float32(127)
        var qx = Scalar[KVDT](0)
        var qy = Scalar[KVDT](0)
        if sx != Float32(0):
            var qf = xv / sx
            var qi = Int(qf + Float32(0.5)) if qf >= Float32(0) else Int(qf - Float32(0.5))
            if qi > 127: qi = 127
            if qi < -127: qi = -127
            qx = rebind[Scalar[KVDT]](Scalar[DType.int8](qi))
        if sy != Float32(0):
            var qf = yv / sy
            var qi = Int(qf + Float32(0.5)) if qf >= Float32(0) else Int(qf - Float32(0.5))
            if qi > 127: qi = 127
            if qi < -127: qi = -127
            qy = rebind[Scalar[KVDT]](Scalar[DType.int8](qi))
        Kc[unsafe_offset=dst] = qx
        Vc[unsafe_offset=dst] = qy
        if d == 0:
            var si = ((Int(slot) * NX) + p) * NKVH + kvh
            Ksc[unsafe_offset=si] = sx
            Vsc[unsafe_offset=si] = sy
    else:
        Kc[unsafe_offset=dst] = rebind[Scalar[KVDT]](kb[unsafe_offset=src])
        Vc[unsafe_offset=dst] = rebind[Scalar[KVDT]](vb[unsafe_offset=src])


def mg_silu_mul(gate: F32P, up: F32P, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var g = gate[unsafe_offset=i]
        gate[unsafe_offset=i] = (g / (Float32(1) + exp(-g))) * up[unsafe_offset=i]


def mg_attn_batch[
    HD: Int, NQH: Int, NKVH: Int, WINDOW: Int, NAT: Int, NX: Int
](
    Q: F32P,
    Kc: KVP,
    Vc: KVP,
    O: F32P,
    Ksc: F32P,
    Vsc: F32P,
    tab: I32P,
    pos0: Int32,
    slot: Int32,
):
    """Causal batched GQA decode/prefill: Grid=(NQH, m), Block=MG_NT."""
    var h = Int(block_idx.x)
    var r = Int(block_idx.y)
    var kvh = h // (NQH // NKVH)
    var tid = Int(thread_idx.x)
    var wave = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var T = Int(pos0) + r + 1
    var t_start = 0 if WINDOW == 0 else max(0, T - WINDOW)
    var scale = Float32(1) / sqrt(Float32(HD))

    var qs = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[HD]())
    var scores = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT]())
    var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[MG_NT // WARP_SIZE]())

    var qoff = (r * NQH + h) * HD
    if tid < HD:
        qs[tid] = Q[unsafe_offset=qoff + tid]
    barrier()

    var m_run = NEG
    var l_run = Float32(0)
    var o = Float32(0)

    var t0 = t_start
    while t0 < T:
        var n = min(MG_NT, T - t0)
        var s = NEG
        if tid < n:
            var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + tid, Int(slot), kvh)
            var ksc = Float32(1)
            comptime if KVQ8:
                ksc = Ksc[unsafe_offset=((Int(slot) * NX) + t0 + tid) * NKVH + kvh]
            comptime if ATTN_SEQ:
                var accs = Float32(0)
                for d in range(HD):
                    accs = fma(qs.ptr.unsafe_load[width=1](d), Kc.unsafe_load[width=1](kb + d).cast[DType.float32]() * ksc, accs)
                s = accs * scale
            else:
                var acc = SIMD[f32, 8](0)
                comptime for d in range(0, HD, 8):
                    var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](d))
                    var kv = Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]() * ksc
                    acc = fma(qv, kv, acc)
                s = acc.reduce_add() * scale
        var wmax = warp.max(s)
        if lane == 0:
            red[wave] = wmax
        barrier()
        var m_blk = NEG
        comptime for w in range(MG_NT // WARP_SIZE):
            m_blk = max(m_blk, rebind[Float32](red[w]))
        var m_new = max(m_run, m_blk)
        var alpha = exp(m_run - m_new)
        var e = Float32(0) if tid >= n else exp(s - m_new)
        scores[tid] = e
        var wsum = warp.sum(e)
        if lane == 0:
            red[wave] = wsum
        barrier()
        var csum = Float32(0)
        comptime for w in range(MG_NT // WARP_SIZE):
            csum += rebind[Float32](red[w])
        l_run = l_run * alpha + csum
        m_run = m_new
        o = o * alpha
        if tid < HD:
            for j in range(n):
                var vb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, t0 + j, Int(slot), kvh)
                var vsc = Float32(1)
                comptime if KVQ8:
                    vsc = Vsc[unsafe_offset=((Int(slot) * NX) + t0 + j) * NKVH + kvh]
                o = fma(rebind[Float32](scores[j]), Vc[unsafe_offset=vb + tid].cast[DType.float32]() * vsc, o)
        barrier()
        t0 += MG_NT

    if tid < HD:
        O[unsafe_offset=qoff + tid] = o / l_run


def mg_attn_batch_tiled[
    HD: Int, NQH: Int, NKVH: Int, WINDOW: Int, NAT: Int, NX: Int, BQ: Int = 8, BK: Int = 32
](
    Q: F32P,
    Kc: KVP,
    Vc: KVP,
    O: F32P,
    Ksc: F32P,
    Vsc: F32P,
    tab: I32P,
    pos0: Int32,
    slot: Int32,
    m_rows: Int32,
):
    var h = Int(block_idx.x)
    var r0 = Int(block_idx.y) * BQ
    var kvh = h // (NQH // NKVH)
    var tid = Int(thread_idx.x)
    var wave = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var m = Int(m_rows)
    var last = min(r0 + BQ, m)
    var scale = Float32(1) / sqrt(Float32(HD))
    var qs = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BQ * HD]())
    var kt = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BK * (HD + 4)]())
    var vt = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BK * (HD + 4)]())
    var scores = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BQ * BK]())
    var alds = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BQ]())
    var llds = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[BQ]())
    var idx = tid
    while idx < BQ * HD:
        var rr = idx // HD
        var dd = idx % HD
        var r = r0 + rr
        qs[idx] = Q[unsafe_offset=(r * NQH + h) * HD + dd] if r < m else Float32(0)
        idx += MG_NT
    barrier()
    var t_first = Int(pos0) + r0 + 1
    var t_start0 = 0 if WINDOW == 0 else max(0, t_first - WINDOW)
    var t_end = Int(pos0) + last
    var m_run = SIMD[f32, BQ](NEG)
    var l_run = SIMD[f32, BQ](0)
    var os = SIMD[f32, BQ](0)
    if tid < BQ:
        llds[tid] = Float32(0)
    var t0 = t_start0
    while t0 < t_end:
        comptime if KVQ8:
            var nv = BK * HD // 16
            var vi = tid
            while vi < nv:
                var j = (vi * 16) // HD
                var d = (vi * 16) % HD
                var jg = t0 + j
                if jg < t_end:
                    var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, jg, Int(slot), kvh)
                    var ksc = Ksc[unsafe_offset=((Int(slot) * NX) + jg) * NKVH + kvh]
                    var vsc = Vsc[unsafe_offset=((Int(slot) * NX) + jg) * NKVH + kvh]
                    kt.ptr.unsafe_store[width=16](j * (HD + 4) + d, Kc.unsafe_offset(kb + d).unsafe_load[width=16]().cast[DType.float32]() * ksc)
                    vt.ptr.unsafe_store[width=16](j * (HD + 4) + d, Vc.unsafe_offset(kb + d).unsafe_load[width=16]().cast[DType.float32]() * vsc)
                else:
                    kt.ptr.unsafe_store[width=16](j * (HD + 4) + d, SIMD[f32, 16](0))
                    vt.ptr.unsafe_store[width=16](j * (HD + 4) + d, SIMD[f32, 16](0))
                vi += MG_NT
        else:
            var nv = BK * HD // 8
            var vi = tid
            while vi < nv:
                var j = (vi * 8) // HD
                var d = (vi * 8) % HD
                var jg = t0 + j
                if jg < t_end:
                    var kb = dkv_tab_off[HD, NKVH, NAT, KVDT](tab, jg, Int(slot), kvh)
                    kt.ptr.unsafe_store[width=8](j * (HD + 4) + d, Kc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]())
                    vt.ptr.unsafe_store[width=8](j * (HD + 4) + d, Vc.unsafe_offset(kb + d).unsafe_load[width=8]().cast[DType.float32]())
                else:
                    kt.ptr.unsafe_store[width=8](j * (HD + 4) + d, SIMD[f32, 8](0))
                    vt.ptr.unsafe_store[width=8](j * (HD + 4) + d, SIMD[f32, 8](0))
                vi += MG_NT
        barrier()
        comptime for phase in range(BQ // (MG_NT // WARP_SIZE)):
            var rr = phase * (MG_NT // WARP_SIZE) + wave
            var r = r0 + rr
            var valid = r < m
            var T_r = Int(pos0) + r + 1
            var t_start_r = 0 if WINDOW == 0 else max(0, T_r - WINDOW)
            var s = NEG
            if valid:
                var jg = t0 + lane
                if jg >= t_start_r and jg < T_r:
                    var acc = SIMD[f32, 8](0)
                    comptime for d in range(0, HD, 8):
                        var qv = rebind[SIMD[f32, 8]](qs.ptr.unsafe_load[width=8](rr * HD + d))
                        var kv = rebind[SIMD[f32, 8]](kt.ptr.unsafe_load[width=8](lane * (HD + 4) + d))
                        acc = fma(qv, kv, acc)
                    s = acc.reduce_add() * scale
            var m_blk = warp.max(s)
            var m_new = max(m_run[rr], m_blk)
            var alpha = Float32(1) if m_blk == NEG else exp(m_run[rr] - m_new)
            var e = Float32(0) if m_blk == NEG else exp(s - m_new)
            scores[rr * BK + lane] = e
            var wsum = warp.sum(e)
            if lane == 0:
                alds[rr] = alpha
                llds[rr] = l_run[rr] * alpha + wsum
            m_run[rr] = m_new
            l_run[rr] = l_run[rr] * alpha + wsum
        barrier()
        if tid < HD:
            comptime for rr in range(BQ):
                var oo = os[rr] * rebind[Float32](alds[rr])
                for j in range(BK):
                    oo = fma(rebind[Float32](scores[rr * BK + j]), vt.ptr.unsafe_load[width=1](j * (HD + 4) + tid), oo)
                os[rr] = oo
        barrier()
        t0 += BK
    if tid < HD:
        comptime for rr in range(BQ):
            var r = r0 + rr
            if r < m:
                O[unsafe_offset=(r * NQH + h) * HD + tid] = os[rr] / rebind[Float32](llds[rr])


def mg_f32_to_bf16(src: F32P, dst: Pointer[BFloat16, MutAnyOrigin], n: Int32):
    """Convert n f32 elements to bf16 (vectorized width 8). Grid=ceildiv(n, MG_NT * 8), Block=MG_NT."""
    var i = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 8
    if i + 8 <= Int(n):
        dst.unsafe_offset(i).unsafe_store[width=8](src.unsafe_offset(i).unsafe_load[width=8]().cast[DType.bfloat16]())
    elif i < Int(n):
        for j in range(i, Int(n)):
            dst[j] = src[j].cast[DType.bfloat16]()


def mg_f32_to_f16(src: F32P, dst: Pointer[Float16, MutAnyOrigin], n: Int32):
    """Convert n f32 elements to f16 (vectorized width 8). Grid=ceildiv(n, MG_NT * 8), Block=MG_NT."""
    var i = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 8
    if i + 8 <= Int(n):
        dst.unsafe_offset(i).unsafe_store[width=8](src.unsafe_offset(i).unsafe_load[width=8]().cast[DType.float16]())
    elif i < Int(n):
        for j in range(i, Int(n)):
            dst[j] = src[j].cast[DType.float16]()
