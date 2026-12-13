from std.math import sqrt, tanh
from std.memory import bitcast
from max.gpu import block_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import row_major, stack_allocation
from ops import F, I
from bkern import AT, NW

comptime U16 = MutPointer[UInt16, MutUntrackedOrigin]
comptime f32 = DType.float32


def embn_k(raw: U16, dst: F, nrm: F, n32: Int32, d32: Int32):
    var row = Int(block_idx.x) * NW + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var d = Int(d32)
    if row >= Int(n32):
        return
    var o = row * d
    var ss: Float32 = 0
    var c = lane
    while c < d:
        var v = bitcast[f32](UInt32(raw[unsafe_offset=o + c]) << 16)
        ss += v * v
        c += 32
    var nn = sqrt(warp.sum(ss))
    if lane == 0:
        nrm[unsafe_offset=row] = nn
    var inv = 1 / max(nn, 1e-6)
    c = lane
    while c < d:
        dst[unsafe_offset=o + c] = bitcast[f32](UInt32(raw[unsafe_offset=o + c]) << 16) * inv
        c += 32


def unit_fwd_k(y: F, yh: F, ys: F, nrm: F, n32: Int32, d32: Int32, inv_tau: Float32):
    var row = Int(block_idx.x) * NW + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var d = Int(d32)
    if row >= Int(n32):
        return
    var o = row * d
    var ss: Float32 = 0
    var c = lane
    while c < d:
        var v = y[unsafe_offset=o + c]
        ss += v * v
        c += 32
    var nn = sqrt(warp.sum(ss))
    if lane == 0:
        nrm[unsafe_offset=row] = nn
    var inv = 1 / max(nn, 1e-6)
    c = lane
    while c < d:
        var v = y[unsafe_offset=o + c] * inv
        yh[unsafe_offset=o + c] = v
        ys[unsafe_offset=o + c] = v * inv_tau
        c += 32


def unit_bwd_k(dyh: F, yh: F, nrm: F, dy: F, n32: Int32, d32: Int32):
    var row = Int(block_idx.x) * NW + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var d = Int(d32)
    if row >= Int(n32):
        return
    var o = row * d
    var dot: Float32 = 0
    var c = lane
    while c < d:
        dot += yh[unsafe_offset=o + c] * dyh[unsafe_offset=o + c]
        c += 32
    dot = warp.sum(dot)
    var nn = nrm[unsafe_offset=row]
    c = lane
    while c < d:
        if nn >= 1e-6:
            dy[unsafe_offset=o + c] = (dyh[unsafe_offset=o + c] - yh[unsafe_offset=o + c] * dot) / nn
        else:
            dy[unsafe_offset=o + c] = dyh[unsafe_offset=o + c] / 1e-6
        c += 32


def cosg_k(yh: F, eh: F, tgt: I, dyh: F, crow: F, n32: Int32, d32: Int32, inv_tau: Float32, w: Float32, upd: Int32):
    var row = Int(block_idx.x) * NW + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var d = Int(d32)
    if row >= Int(n32):
        return
    var o = row * d
    var e = Int(tgt[unsafe_offset=row]) * d
    var dot: Float32 = 0
    var c = lane
    while c < d:
        dot += yh[unsafe_offset=o + c] * eh[unsafe_offset=e + c]
        c += 32
    dot = warp.sum(dot)
    if lane == 0:
        crow[unsafe_offset=row] = dot
    if upd != 0:
        c = lane
        while c < d:
            dyh[unsafe_offset=o + c] = dyh[unsafe_offset=o + c] * inv_tau - w * eh[unsafe_offset=e + c]
            c += 32


def mix_k(y: F, u: F, g: F, n32: Int32):
    var i = Int(block_idx.x) * AT + Int(thread_idx.x)
    if i < Int(n32):
        y[unsafe_offset=i] = y[unsafe_offset=i] + tanh(g[unsafe_offset=0]) * u[unsafe_offset=i]


def gscale_k(x: F, g: F, y: F, n32: Int32):
    var i = Int(block_idx.x) * AT + Int(thread_idx.x)
    if i < Int(n32):
        y[unsafe_offset=i] = x[unsafe_offset=i] * tanh(g[unsafe_offset=0])


def dotg_k(a: F, b: F, n32: Int32, g: F, res: F):
    var tid = Int(thread_idx.x)
    var red = stack_allocation[f32, address_space=AddressSpace.SHARED](row_major[NW]())
    var s: Float32 = 0
    var i = tid
    while i < Int(n32):
        s += a[unsafe_offset=i] * b[unsafe_offset=i]
        i += AT
    s = warp.sum(s)
    if tid % 32 == 0:
        red[tid // 32] = rebind[red.ElementType](s)
    barrier()
    if tid == 0:
        var t: Float32 = 0
        for w in range(NW):
            t += rebind[Float32](red[w])
        var th = tanh(g[unsafe_offset=0])
        res[unsafe_offset=0] = t * (1 - th * th)
