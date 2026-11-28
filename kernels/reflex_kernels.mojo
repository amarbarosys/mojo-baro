# Reflex kernels (serve/reflex.mojo, docs/plans/2026-11-28-reflex.md): the loop-state probe read on the device once
# per decoded position, the act of the reflex (`proj` removes the probe direction, `ban` drops one logit) and the
# top-1 logprob the flight recorder keeps. One block of RT threads each; no host sync of their own.
from max.gpu import lane_id, thread_idx, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from layout import row_major, stack_allocation
from bexp import exp, log

comptime f32 = DType.float32
comptime P32 = Pointer[Float32, MutAnyOrigin]
comptime RT = 256


def block_sum(v: Float32) -> Float32:
    """Sum of v over the RT threads of the block, the same value in every thread (fixed order: deterministic)."""
    var part = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[RT // WARP_SIZE]())
    var w = warp.sum(v)
    if lane_id() == 0:
        part[Int(thread_idx.x) // WARP_SIZE] = rebind[part.ElementType](w)
    barrier()
    var t: Float32 = 0
    comptime for i in range(RT // WARP_SIZE):
        t += rebind[Scalar[f32]](part[i])
    barrier()
    return t


def amar_probe_dot(x: P32, u: P32, bias: Float32, s: P32, pos: Int32, proj: Int32, h: Int32):
    """s[pos] = u . x - bias for the residual row x[h]; with proj != 0 also x -= (u . x) u (u is unit)."""
    var j = Int(thread_idx.x)
    var acc: Float32 = 0
    for k in range(j, Int(h), RT):
        acc += u[k] * x[k]
    var d = block_sum(acc)
    if j == 0:
        s[Int(pos)] = d - bias
    if proj != 0:
        for k in range(j, Int(h), RT):
            x[k] = x[k] - d * u[k]


def amar_set_one(p: P32, idx: Int32, v: Float32):
    """p[idx] = v (the reflex `ban`: one logit to -inf before the draw)."""
    if thread_idx.x == 0 and idx >= 0:
        p[Int(idx)] = v


def amar_top_lp(lg: P32, n: Int32, o: P32, slot: Int32):
    """o[slot] = max(lg) - logsumexp(lg) over n logits: the log probability of the greedy token."""
    var j = Int(thread_idx.x)
    var m: Float32 = -3.0e38
    for k in range(j, Int(n), RT):
        m = max(m, lg[k])
    var part = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[RT // WARP_SIZE]())
    var wm = warp.max(m)
    if lane_id() == 0:
        part[j // WARP_SIZE] = rebind[part.ElementType](wm)
    barrier()
    var mx: Float32 = -3.0e38
    comptime for i in range(RT // WARP_SIZE):
        mx = max(mx, rebind[Scalar[f32]](part[i]))
    barrier()
    var e: Float32 = 0
    for k in range(j, Int(n), RT):
        e += exp(lg[k] - mx)
    var t = block_sum(e)
    if j == 0:
        o[Int(slot)] = -log(t)
