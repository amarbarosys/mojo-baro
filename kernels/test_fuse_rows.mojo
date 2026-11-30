"""Logit fusion kernels vs an f64 host oracle at real VOCAB width
(docs/plans/2026-11-30-fusion-program.md phase 1).

amar_fuse_stats: per member row lse, max and entropy. amar_fuse_rows: the
fused row (written in place into the leader row) for modes 0 weighted,
1 entropy weighted, 2 most confident row, 3 contrast with a plausibility cut.
Checks: every fused element within 2e-3 of the oracle, argmax equal, the
masked set equal (mode 3), and the identity case (two copies of one row,
weights .5/.5) whose argmax must equal the row's own argmax.

Build: ./.venv/bin/mojo build kernels/test_fuse_rows.mojo -I kernels -I serve -o .work/test_fuse_rows
"""
from std.math import exp, log
from std.sys import has_accelerator, exit
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, row_major

from registry import VOCAB
from fuse import amar_fuse_stats, amar_fuse_rows, FUSE_MAX
from sample import SAMP_THREADS

comptime R = 4
comptime x_l = row_major[R, VOCAB]()
comptime s_l = row_major[3 * FUSE_MAX]()


def synthetic_row(seed: UInt64, spread: Float32) -> List[Float32]:
    var row = List[Float32](unsafe_uninit_length=VOCAB)
    var s = seed
    for i in range(VOCAB):
        s = s * 6364136223846793005 + 1442695040888963407
        row[i] = (Float32((s >> 40) & 0xFFFFFF) / Float32(16777216.0)) * spread - spread * 0.6
    for k in range(30):
        s = s * 6364136223846793005 + 1442695040888963407
        row[Int((s >> 33) % UInt64(VOCAB))] = spread * 0.5 + Float32(k) * 0.4
    return row^


def oracle(rows: List[List[Float32]], idx: List[Int], wts: List[Float64], mode: Int, alpha: Float64, beta: Float64) -> List[Float64]:
    var K = len(idx)
    var lse = List[Float64]()
    var mx = List[Float64]()
    var ent = List[Float64]()
    for j in range(K):
        ref x = rows[idx[j]]
        var m = Float64(x[0])
        for i in range(VOCAB):
            m = max(m, Float64(x[i]))
        var z: Float64 = 0
        var zx: Float64 = 0
        for i in range(VOCAB):
            var e = exp(Float64(x[i]) - m)
            z += e
            zx += e * (Float64(x[i]) - m)
        lse.append(m + log(z))
        mx.append(m)
        ent.append(log(z) - zx / z)
    var w = wts.copy()
    if mode == 1:
        var t: Float64 = 0
        for j in range(K):
            w[j] = wts[j] * max(1.0 - ent[j] / log(Float64(VOCAB)), 0.0)
            t += w[j]
        for j in range(K):
            w[j] = w[j] / t
    elif mode == 2:
        var b = 0
        for j in range(1, K):
            if ent[j] < ent[b]:
                b = j
        for j in range(K):
            w[j] = 1.0 if j == b else 0.0
    elif mode == 3:
        w[0] = 1.0
        for j in range(1, K):
            w[j] = -alpha * wts[j]
    var out = List[Float64](unsafe_uninit_length=VOCAB)
    for i in range(VOCAB):
        var a: Float64 = 0
        for j in range(K):
            if w[j] != 0:
                a += w[j] * (Float64(rows[idx[j]][i]) - lse[j])
        if mode == 3 and Float64(rows[idx[0]][i]) - mx[0] < log(beta):
            a = -3.4028234663852886e38
        out[i] = a
    return out^


def run_case(ctx: DeviceContext, rows: List[List[Float32]], idx: List[Int], wts: List[Float64], mode: Int, alpha: Float64, beta: Float64, name: String, mut fails: Int) raises:
    var h = ctx.enqueue_create_host_buffer[DType.float32](R * VOCAB)
    ctx.synchronize()
    for r in range(R):
        for i in range(VOCAB):
            h[r * VOCAB + i] = rows[r][i]
    var d = ctx.enqueue_create_buffer[DType.float32](R * VOCAB)
    var sd = ctx.enqueue_create_buffer[DType.float32](3 * FUSE_MAX)
    ctx.enqueue_copy(dst_buf=d, src_buf=h)
    var rv = SIMD[DType.int32, FUSE_MAX](0)
    var wv = SIMD[DType.float32, FUSE_MAX](0)
    for j in range(len(idx)):
        rv[j] = Int32(idx[j])
        wv[j] = Float32(wts[j])
    var X = TileTensor(d, x_l)
    var S = TileTensor(sd, s_l)
    ctx.enqueue_function[amar_fuse_stats[type_of(x_l), type_of(s_l)]](X, S, rv, Int32(VOCAB), grid_dim=len(idx), block_dim=SAMP_THREADS)
    ctx.enqueue_function[amar_fuse_rows[type_of(x_l), type_of(s_l)]](
        X, S, rv, wv, Int32(len(idx)), Int32(VOCAB), Int32(mode), Float32(alpha), Float32(beta), grid_dim=(VOCAB + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=h, src_buf=d)
    ctx.synchronize()
    var exp_row = oracle(rows, idx, wts, mode, alpha, beta)
    var base = idx[0] * VOCAB
    var maxd: Float64 = 0
    var maskbad = 0
    var ga = 0
    var ea = 0
    for i in range(VOCAB):
        var g = Float64(h[base + i])
        var e = exp_row[i]
        var gm = g <= -3.0e38
        var em = e <= -3.0e38
        if gm != em:
            maskbad += 1
        elif not gm:
            maxd = max(maxd, abs(g - e))
        if g > Float64(h[base + ga]):
            ga = i
        if e > exp_row[ea]:
            ea = i
    if maxd <= 2e-3 and maskbad == 0 and ga == ea:
        print("PASS", name, ": max |d|", maxd, "argmax", ga)
    else:
        print("FAIL", name, ": max |d|", maxd, "mask mismatches", maskbad, "argmax dev", ga, "host", ea)
        fails += 1


def main() raises:
    comptime assert has_accelerator(), "Requires a GPU"
    var ctx = DeviceContext()
    var rows = List[List[Float32]]()
    var spreads: List[Float32] = [14.0, 9.0, 20.0, 12.0]
    for r in range(R):
        rows.append(synthetic_row(UInt64(77 + 13 * r), spreads[r]))
    var fails = 0
    run_case(ctx, rows, [0, 1, 2], [1.0 / 3, 1.0 / 3, 1.0 / 3], 0, 0.5, 0.1, "mode0 equal k3", fails)
    run_case(ctx, rows, [2, 0, 3, 1], [0.4, 0.3, 0.2, 0.1], 0, 0.5, 0.1, "mode0 weighted k4 permuted", fails)
    run_case(ctx, rows, [1, 3, 0], [1.0, 1.0, 1.0], 1, 0.5, 0.1, "mode1 entropy k3", fails)
    run_case(ctx, rows, [3, 1, 2], [1.0, 1.0, 1.0], 2, 0.5, 0.1, "mode2 maxconf k3", fails)
    run_case(ctx, rows, [2, 1], [1.0, 1.0], 3, 0.5, 0.1, "mode3 contrast a.5 b.1", fails)
    var own = 0
    for i in range(VOCAB):
        if rows[1][i] > rows[1][own]:
            own = i
    var before = fails
    run_case(ctx, rows, [1, 1], [0.5, 0.5], 0, 0.5, 0.1, "identity two copies", fails)
    if fails == before:
        var o = oracle(rows, [1, 1], [0.5, 0.5], 0, 0.5, 0.1)
        var oa = 0
        for i in range(VOCAB):
            if o[i] > o[oa]:
                oa = i
        if oa != own:
            print("FAIL identity: fused argmax", oa, "row argmax", own)
            fails += 1
        else:
            print("PASS identity: fused argmax equals the single row argmax", own)
    if fails > 0:
        print("FAIL:", fails, "checks failed")
        exit(1)
    print("PASS: fusion kernels match the f64 oracle on", R, "rows at VOCAB", VOCAB)
