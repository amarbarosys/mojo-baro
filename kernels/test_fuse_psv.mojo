"""Logit PSV (lane features item 9): amar_fuse_bias and amar_fuse_vote vs a float64 host oracle at real VOCAB width.

Bias: x[i] += s * z(k, i), z a standard normal from Philox stream 8 and 9 keyed by (k, token id i), the same
for every position. Checked: device within 2e-4 * max(1, s) of the oracle (Box-Muller in float64 on the same
uniforms; the device cos is float32), scale 0 and an untouched member row bit-equal, the bias of one seed does
not change with the row (deterministic), two seeds differ, and the z sample over VOCAB has mean and variance of a
standard normal (|mean| < 0.02, variance in 0.95..1.05).
Vote: every member's argmax gets one vote; winner = most votes, tie = larger summed log-prob over members
(stats normaliser), tie again = lower token id. Cases: a majority, a 2-2 split decided by log-prob (both
directions), an all-different split, one member. The output row holds 0 at the winner and the invalid floor
elsewhere. The 2-2 cases are the known-bad cases: the oracle with the tie rule inverted must disagree with the
device on them, else the vote checker could not see a tie-break bug.

Mutant builds (-D FUSE_PSV_MUTANT=1 wrong token key, 2 inverted tie-break, 3 sign flip) must fail this test:
bench/check-fuse-mutants.sh.

Build: ./.venv/bin/mojo build kernels/test_fuse_psv.mojo -I kernels -I serve -o .work/feat/sample/test_fuse_psv
"""
from std.math import exp, log, sqrt, cos
from std.sys import has_accelerator, exit
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, row_major

from registry import VOCAB
from fuse import amar_fuse_stats, amar_fuse_bias, amar_fuse_vote, FUSE_MAX
from sample import SAMP_THREADS
from sample_ref import rng_word, unif

comptime R = 4
comptime WWK = 8
comptime xw_l = row_major[WWK, VOCAB]()
comptime x_l = row_major[R, VOCAB]()
comptime s_l = row_major[3 * FUSE_MAX]()
comptime FLOOR = -3.4028234663852886e38


def synthetic_row(seed: UInt64) -> List[Float32]:
    var row = List[Float32](unsafe_uninit_length=VOCAB)
    var s = seed
    for i in range(VOCAB):
        s = s * 6364136223846793005 + 1442695040888963407
        row[i] = (Float32((s >> 40) & 0xFFFFFF) / Float32(16777216.0)) * 10.0 - 6.0
    return row^


def z_ref(seed: UInt64, i: Int) -> Float64:
    var u1 = Float64(unif(rng_word(seed, 0, 0, 8, i)))
    var u2 = Float64(unif(rng_word(seed, 0, 0, 9, i)))
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2)


def upload(ctx: DeviceContext, rows: List[List[Float32]]) raises -> DeviceBuffer[DType.float32]:
    var h = ctx.enqueue_create_host_buffer[DType.float32](R * VOCAB)
    ctx.synchronize()
    for r in range(R):
        for i in range(VOCAB):
            h[r * VOCAB + i] = rows[r][i]
    var d = ctx.enqueue_create_buffer[DType.float32](R * VOCAB)
    ctx.enqueue_copy(dst_buf=d, src_buf=h)
    ctx.synchronize()
    return d^


def download(ctx: DeviceContext, d: DeviceBuffer[DType.float32]) raises -> List[Float32]:
    var h = ctx.enqueue_create_host_buffer[DType.float32](R * VOCAB)
    ctx.enqueue_copy(dst_buf=h, src_buf=d)
    ctx.synchronize()
    var out = List[Float32](unsafe_uninit_length=R * VOCAB)
    for i in range(R * VOCAB):
        out[i] = h[i]
    return out^


def run_bias(ctx: DeviceContext, rows: List[List[Float32]], idx: List[Int], scales: List[Float32], seeds: List[UInt64]) raises -> List[Float32]:
    var d = upload(ctx, rows)
    var rv = SIMD[DType.int32, FUSE_MAX](0)
    var sv = SIMD[DType.float32, FUSE_MAX](0)
    var kv = SIMD[DType.uint64, FUSE_MAX](0)
    for j in range(len(idx)):
        rv[j] = Int32(idx[j])
        sv[j] = scales[j]
        kv[j] = seeds[j]
    ctx.enqueue_function[amar_fuse_bias[type_of(x_l)]](TileTensor(d, x_l), rv, sv, kv, Int32(VOCAB), grid_dim=((VOCAB + 255) // 256, len(idx)), block_dim=256)
    return download(ctx, d)


def lse_of(x: List[Float32], base: Int) -> Float64:
    var m = Float64(x[base])
    for i in range(VOCAB):
        m = max(m, Float64(x[base + i]))
    var z: Float64 = 0
    for i in range(VOCAB):
        z += exp(Float64(x[base + i]) - m)
    return m + log(z)


def argmax_of(x: List[Float32], base: Int) -> Int:
    var b = 0
    for i in range(VOCAB):
        if x[base + i] > x[base + b]:
            b = i
    return b


def vote_ref(flat: List[Float32], idx: List[Int], invert_tie: Bool) -> Int:
    var K = len(idx)
    var am = List[Int]()
    var lse = List[Float64]()
    for j in range(K):
        am.append(argmax_of(flat, idx[j] * VOCAB))
        lse.append(lse_of(flat, idx[j] * VOCAB))
    var best = -1
    var bv = 0
    var bl: Float64 = 0
    for a in range(K):
        var c = am[a]
        var votes = 0
        var lp: Float64 = 0
        for j in range(K):
            if am[j] == c:
                votes += 1
            lp += Float64(flat[idx[j] * VOCAB + c]) - lse[j]
        var better = votes > bv
        if votes == bv and best >= 0:
            var cmp = (lp < bl) if invert_tie else (lp > bl)
            better = cmp or (lp == bl and c < best)
        if better:
            best = c
            bv = votes
            bl = lp
    return best


def run_vote(ctx: DeviceContext, rows: List[List[Float32]], idx: List[Int]) raises -> List[Float32]:
    var d = upload(ctx, rows)
    var sd = ctx.enqueue_create_buffer[DType.float32](3 * FUSE_MAX)
    var rv = SIMD[DType.int32, FUSE_MAX](0)
    for j in range(len(idx)):
        rv[j] = Int32(idx[j])
    var X = TileTensor(d, x_l)
    var S = TileTensor(sd, s_l)
    ctx.enqueue_function[amar_fuse_stats[type_of(x_l), type_of(s_l)]](X, S, rv, Int32(VOCAB), grid_dim=len(idx), block_dim=SAMP_THREADS)
    ctx.enqueue_function[amar_fuse_vote[type_of(x_l), type_of(s_l)]](X, S, rv, Int32(len(idx)), Int32(VOCAB), grid_dim=1, block_dim=SAMP_THREADS)
    return download(ctx, d)


def vote_case(ctx: DeviceContext, rows: List[List[Float32]], idx: List[Int], name: String, needs_tie: Bool, mut fails: Int) raises:
    var flat = List[Float32](unsafe_uninit_length=R * VOCAB)
    for r in range(R):
        for i in range(VOCAB):
            flat[r * VOCAB + i] = rows[r][i]
    var want = vote_ref(flat, idx, False)
    var out = run_vote(ctx, rows, idx)
    var got = -1
    var zeros = 0
    var floor_bad = 0
    var base = idx[0] * VOCAB
    for i in range(VOCAB):
        if out[base + i] == 0.0:
            zeros += 1
            got = i
        elif Float64(out[base + i]) != FLOOR:
            floor_bad += 1
    var ok = got == want and zeros == 1 and floor_bad == 0
    if needs_tie:
        var wrong = vote_ref(flat, idx, True)
        if wrong == want:
            print("FAIL", name, ": known-bad case (inverted tie-break) gives the same winner, the case cannot see a tie-break bug")
            fails += 1
    if ok:
        print("PASS vote", name, ": winner", got)
    else:
        print("FAIL vote", name, ": device winner", got, "host", want, "zeros", zeros, "non-floor entries", floor_bad)
        fails += 1


def boost(mut row: List[Float32], tok: Int, v: Float32):
    row[tok] = v


def ww_mode(ctx: DeviceContext) raises:
    # Capture harness (bench/feat/sample/ww.sh): 8 member rows, so amar_fuse_bias runs 970 x 8 workgroups; the 12th
    # dispatch of each kernel is the one rocprofv3 traces. amar_fuse_vote is one workgroup by design.
    var rows = List[List[Float32]]()
    for r in range(WWK):
        rows.append(synthetic_row(UInt64(31 + 7 * r)))
    var h = ctx.enqueue_create_host_buffer[DType.float32](WWK * VOCAB)
    ctx.synchronize()
    for r in range(WWK):
        for i in range(VOCAB):
            h[r * VOCAB + i] = rows[r][i]
    var d = ctx.enqueue_create_buffer[DType.float32](WWK * VOCAB)
    var sd = ctx.enqueue_create_buffer[DType.float32](3 * FUSE_MAX)
    var rv = SIMD[DType.int32, FUSE_MAX](0)
    var sv = SIMD[DType.float32, FUSE_MAX](0)
    var kv = SIMD[DType.uint64, FUSE_MAX](0)
    for j in range(WWK):
        rv[j] = Int32(j)
        sv[j] = 1.0
        kv[j] = UInt64(11 + j)
    for it in range(14):
        ctx.enqueue_copy(dst_buf=d, src_buf=h)
        ctx.synchronize()
        ctx.enqueue_function[amar_fuse_bias[type_of(xw_l)]](TileTensor(d, xw_l), rv, sv, kv, Int32(VOCAB), grid_dim=((VOCAB + 255) // 256, WWK), block_dim=256)
        ctx.enqueue_function[amar_fuse_stats[type_of(xw_l), type_of(s_l)]](TileTensor(d, xw_l), TileTensor(sd, s_l), rv, Int32(VOCAB), grid_dim=WWK, block_dim=SAMP_THREADS)
        ctx.enqueue_function[amar_fuse_vote[type_of(xw_l), type_of(s_l)]](TileTensor(d, xw_l), TileTensor(sd, s_l), rv, Int32(WWK), Int32(VOCAB), grid_dim=1, block_dim=SAMP_THREADS)
        ctx.synchronize()
    print("ww harness: 14 launches of amar_fuse_bias, amar_fuse_stats and amar_fuse_vote over", WWK, "rows")


def main() raises:
    comptime assert has_accelerator(), "Requires a GPU"
    var ctx = DeviceContext()
    if getenv("FP_WW", "0") == "1":
        ww_mode(ctx)
        return
    var rows = List[List[Float32]]()
    for r in range(R):
        rows.append(synthetic_row(UInt64(31 + 7 * r)))
    var fails = 0
    var flat = List[Float32](unsafe_uninit_length=R * VOCAB)
    for r in range(R):
        for i in range(VOCAB):
            flat[r * VOCAB + i] = rows[r][i]

    var got = run_bias(ctx, rows, [0, 1, 2], [1.5, 0.0, 0.7], [UInt64(11), UInt64(12), UInt64(13)])
    var maxd: Float64 = 0
    for i in range(VOCAB):
        var e0 = Float64(rows[0][i]) + 1.5 * z_ref(11, i)
        var e2 = Float64(rows[2][i]) + 0.7 * z_ref(13, i)
        maxd = max(maxd, abs(Float64(got[i]) - e0) / 1.5)
        maxd = max(maxd, abs(Float64(got[2 * VOCAB + i]) - e2) / 0.7)
    var zero_bad = 0
    for i in range(VOCAB):
        if got[VOCAB + i] != rows[1][i] or got[3 * VOCAB + i] != rows[3][i]:
            zero_bad += 1
    if maxd > 2e-4 or zero_bad != 0:
        print("FAIL bias: max normalised deviation", maxd, "scale-0 or unlisted rows changed:", zero_bad)
        fails += 1
    else:
        print("PASS bias: max normalised deviation", maxd, "from the float64 oracle; scale-0 and unlisted rows bit-equal")
    var got2 = run_bias(ctx, rows, [0, 1], [1.5, 1.5], [UInt64(11), UInt64(99)])
    var same_seed = 0
    var diff_seed = 0
    for i in range(VOCAB):
        if got2[i] == got[i]:
            same_seed += 1
        if got2[VOCAB + i] != got[VOCAB + i]:
            diff_seed += 1
    if same_seed != VOCAB or diff_seed < VOCAB // 2:
        print("FAIL bias determinism: same seed equal", same_seed, "of", VOCAB, "; other seed differs", diff_seed)
        fails += 1
    else:
        print("PASS bias determinism: same seed identical on a second launch, other seed differs at", diff_seed, "tokens")
    var mean: Float64 = 0
    var sq: Float64 = 0
    for i in range(VOCAB):
        var z = Float64(got[i] - rows[0][i]) / 1.5
        mean += z
        sq += z * z
    mean /= Float64(VOCAB)
    var variance = sq / Float64(VOCAB) - mean * mean
    if abs(mean) > 0.02 or variance < 0.95 or variance > 1.05:
        print("FAIL bias distribution: mean", mean, "variance", variance)
        fails += 1
    else:
        print("PASS bias distribution: mean", mean, "variance", variance)

    var a = 1000
    var b = 2000
    var c = 3000
    var d = 4000
    var maj = List[List[Float32]]()
    for r in range(R):
        maj.append(rows[r].copy())
    boost(maj[0], a, 30.0)
    boost(maj[1], a, 30.0)
    boost(maj[2], b, 30.0)
    boost(maj[3], c, 30.0)
    vote_case(ctx, maj, [0, 1, 2, 3], "majority 2-1-1", False, fails)
    var tie = List[List[Float32]]()
    for r in range(R):
        tie.append(rows[r].copy())
    boost(tie[0], a, 30.0)
    boost(tie[1], a, 30.0)
    boost(tie[2], b, 30.0)
    boost(tie[3], b, 30.0)
    boost(tie[0], b, 20.0)
    boost(tie[1], b, 20.0)
    vote_case(ctx, tie, [0, 1, 2, 3], "2-2 split, token b ahead on log-prob", True, fails)
    var tie2 = List[List[Float32]]()
    for r in range(R):
        tie2.append(rows[r].copy())
    boost(tie2[0], a, 30.0)
    boost(tie2[1], a, 30.0)
    boost(tie2[2], b, 30.0)
    boost(tie2[3], b, 30.0)
    boost(tie2[2], a, 20.0)
    boost(tie2[3], a, 20.0)
    vote_case(ctx, tie2, [0, 1, 2, 3], "2-2 split, token a ahead on log-prob", True, fails)
    var alld = List[List[Float32]]()
    for r in range(R):
        alld.append(rows[r].copy())
    boost(alld[0], a, 30.0)
    boost(alld[1], b, 31.0)
    boost(alld[2], c, 29.0)
    boost(alld[3], d, 28.0)
    vote_case(ctx, alld, [0, 1, 2, 3], "all different, decided by summed log-prob", False, fails)
    vote_case(ctx, maj, [2], "single member", False, fails)
    vote_case(ctx, maj, [3, 1, 0], "permuted members 3,1,0", False, fails)
    if fails > 0:
        print("FAIL:", fails, "checks failed")
        exit(1)
    print("PASS: amar_fuse_bias and amar_fuse_vote match the oracle at VOCAB", VOCAB)
