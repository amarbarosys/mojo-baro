"""Logit shaping (lane features items 1 and 2): kernels/logit_shape.mojo and serve/samplers.mojo against the
independent oracles in serve/sample_ref.mojo (float64 textbook forms, full sorts, brute-force DRY).

Rows: real decode logits rows .work/feat/sample/rows/*.bin (bench/feat/sample/mkrows.sh: three prompts, four
steps each, raw pre-penalty rows of the q4 pack). Fewer than three real rows fail the test unless
LS_SYNTH_OK=1 (then the verdict says UNVERIFIED real rows); two synthetic rows always run as well.

Checks per row, each device launch against its oracle:
  sigma    kept set equal as a set for n in 0.5, 1, 2, 4; S[3] within 1e-5 relative of the float64 sigma
  typical  kept set equal as a set for p in 0.1, 0.5, 0.9, 0.99; S[1] logZ and S[2] H within 2e-4 absolute
  xtc      kept set and fired flag equal for (prob, threshold, counter) in a table that fires and does not
  dyn      Td within 1e-4 relative of the float64 Td; the row equals x * (T / Td) bit for bit (f32 division on S[5])
  stack    sigma, typical, xtc and dyn together against the oracles applied in the same order
  add      amar_logit_add bit-equal to add_ref: positive and negative bias, a ban (<= -100), an id past the vocab
  off      every stage off leaves the row bit-equal and S zero
  dry      samplers.dry_pairs equals dry_pairs_ref (brute force) on random and on prompt-derived histories with
           breakers; z_array on known strings; merge_pairs clamps and caps
One known-bad case per checker (a flipped mask entry, a mutated add value, a Td off by 1 percent, a changed DRY
penalty): each must be rejected, else the checker is void and the test fails.

Build: ./.venv/bin/mojo build kernels/test_logit_shape.mojo -I kernels -I serve -I . -o .work/feat/sample/test_logit_shape
"""
from std.math import tanh
from std.os import listdir, getenv
from std.sys import has_accelerator, exit

from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, row_major
from std.utils.numerics import nan

from registry import *
from sample import SAMP_THREADS, SAMP_CAP
from logit_shape import amar_logit_add, amar_logit_shape, amar_logit_softcap, ADD_THREADS
from sample_ref import add_ref, nsigma_ref, typical_ref, xtc_ref, dyn_ref, dry_pairs_ref, is_valid
from samplers import dry_pairs, merge_pairs, z_array, token_has_breaker, shape_word, SH_BIAS, SH_DRY, SH_TYPICAL
from serve_proto import default_sample_params

comptime x_l = row_major[1, VOCAB]()
comptime s_l = row_major[8]()
comptime i_l = row_major[SAMP_CAP]()
comptime n_l = row_major[1]()
comptime WWR = 192
comptime xw_l = row_major[WWR, VOCAB]()
comptime sw_l = row_major[8 * WWR]()


def path_exists(path: String) -> Bool:
    try:
        with open(path, "r") as f:
            _ = f.read_bytes(1)
        return True
    except:
        return False


def load_row(path: String) raises -> List[Float32]:
    with open(path, "r") as f:
        var data = f.read_bytes()
        var n = len(data) // 4
        var row = List[Float32](unsafe_uninit_length=n)
        var p = data.unsafe_ptr().unsafe_bitcast[Float32]()
        for i in range(n):
            row[i] = p[i]
        return row^


def synthetic_row(seed: UInt64) -> List[Float32]:
    var row = List[Float32](unsafe_uninit_length=VOCAB)
    var s = seed
    for i in range(VOCAB):
        s = s * 6364136223846793005 + 1442695040888963407
        var u = Float32((s >> 40) & 0xFFFFFF) / Float32(16777216.0)
        row[i] = u * 12.0 - 8.0
    for k in range(40):
        s = s * 6364136223846793005 + 1442695040888963407
        var idx = Int((s >> 33) % UInt64(VOCAB))
        row[idx] = 6.0 + Float32(k) * 0.35
    return row^


def upload(ctx: DeviceContext, row: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var h = ctx.enqueue_create_host_buffer[DType.float32](VOCAB)
    ctx.synchronize()
    for i in range(VOCAB):
        h[i] = row[i]
    var d = ctx.enqueue_create_buffer[DType.float32](VOCAB)
    ctx.enqueue_copy(dst_buf=d, src_buf=h)
    ctx.synchronize()
    return d^


def download(ctx: DeviceContext, d: DeviceBuffer[DType.float32], n: Int) raises -> List[Float32]:
    var h = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=h, src_buf=d)
    ctx.synchronize()
    var out = List[Float32](unsafe_uninit_length=n)
    for i in range(n):
        out[i] = h[i]
    return out^


def run_shape(
    ctx: DeviceContext, row: List[Float32], sigma: Float32, typical: Float32, xp: Float32, xt: Float32,
    dr: Float32, de: Float32, temp: Float32, seed: UInt64, counter: UInt64,
) raises -> Tuple[List[Float32], List[Float32]]:
    var xd = upload(ctx, row)
    var sd = ctx.enqueue_create_buffer[DType.float32](8)
    ctx.enqueue_function[amar_logit_shape[type_of(x_l), type_of(s_l)]](
        TileTensor(xd, x_l), TileTensor(sd, s_l), Int32(VOCAB), sigma, typical, xp, xt, dr, de, temp, seed, counter,
        grid_dim=1, block_dim=SAMP_THREADS,
    )
    var out = download(ctx, xd, VOCAB)
    var s = download(ctx, sd, 8)
    return (out^, s^)


def softcap_check(ctx: DeviceContext, mut fails: Int) raises:
    var row = synthetic_row(1234)
    row[0] = -60.0
    row[1] = 60.0
    row[2] = 0.0
    row[3] = nan[DType.float32]()
    var xd = upload(ctx, row)
    ctx.enqueue_function[amar_logit_softcap[type_of(x_l)]](
        TileTensor(xd, x_l), Int32(VOCAB), Float32(30), grid_dim=(VOCAB + 255) // 256, block_dim=256,
    )
    var result = download(ctx, xd, VOCAB)
    for i in range(VOCAB):
        if not is_valid(row[i]):
            if is_valid(result[i]):
                print("FAIL: softcap made an invalid logit valid at", i)
                fails += 1
            continue
        var expected = 30.0 * tanh(Float64(row[i]) / 30.0)
        if not is_valid(result[i]) or not abs_ok(Float64(result[i]), expected, 1e-5):
            print("FAIL: softcap at", i, "expected", expected, "got", result[i])
            fails += 1
            return


def keep_diff(res: List[Float32], keep: List[Bool]) -> Int:
    var bad = 0
    for i in range(len(res)):
        if is_valid(res[i]) != keep[i]:
            bad += 1
    return bad


def count_keep(keep: List[Bool]) -> Int:
    var c = 0
    for i in range(len(keep)):
        if keep[i]:
            c += 1
    return c


def apply_keep(row: List[Float32], keep: List[Bool]) -> List[Float32]:
    var r = List[Float32](unsafe_uninit_length=len(row))
    for i in range(len(row)):
        r[i] = row[i] if keep[i] else nan[DType.float32]()
    return r^


def rel_ok(a: Float64, b: Float64, tol: Float64) -> Bool:
    var d = a - b
    if d < 0:
        d = -d
    var m = b if b >= 0 else -b
    return d <= tol * (m if m > 1e-30 else 1.0)


def abs_ok(a: Float64, b: Float64, tol: Float64) -> Bool:
    var d = a - b
    if d < 0:
        d = -d
    return d <= tol


def row_checks(ctx: DeviceContext, name: String, row: List[Float32], mut fails: Int, mut removed_total: Int, mut fired: Int, mut not_fired: Int) raises:
    var nsig: List[Float32] = [0.5, 1.0, 2.0, 4.0]
    for q in range(len(nsig)):
        var r = run_shape(ctx, row, nsig[q], 1.0, 0.0, 0.1, 0.0, 1.0, 0.7, 7, 3)
        var o = nsigma_ref(row, nsig[q])
        var bad = keep_diff(r[0], o[0])
        var ok_sigma = rel_ok(Float64(r[1][3]), o[1], 1e-5)
        if bad != 0 or not ok_sigma:
            print("FAIL sigma", name, "n", nsig[q], "set mismatches", bad, "sigma dev/host", r[1][3], o[1])
            fails += 1
        removed_total += VOCAB - count_keep(o[0])
    var typ: List[Float32] = [0.1, 0.5, 0.9, 0.99]
    for q in range(len(typ)):
        var r = run_shape(ctx, row, 0.0, typ[q], 0.0, 0.1, 0.0, 1.0, 0.7, 7, 3)
        var o = typical_ref(row, typ[q])
        var bad = keep_diff(r[0], o[0])
        var ok_s = abs_ok(Float64(r[1][1]), o[1], 2e-4) and abs_ok(Float64(r[1][2]), o[2], 2e-4)
        if bad != 0 or not ok_s:
            var kept = count_keep(o[0])
            var lz = r[1][1]
            var hh = r[1][2]
            print("FAIL typical", name, "p", typ[q], "set mismatches", bad, "logZ dev/host", lz, o[1], "H dev/host", hh, o[2], "kept host", kept)
            fails += 1
        if typ[q] < 0.6 and count_keep(o[0]) >= VOCAB - 1:
            print("FAIL typical", name, "p", typ[q], "removed nothing: the stage is inert on this row")
            fails += 1
    var xp: List[Float32] = [1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    var xt: List[Float32] = [0.1, 0.02, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]
    var xc: List[UInt64] = [11, 12, 0, 1, 2, 3, 4, 5]
    for q in range(len(xp)):
        var r = run_shape(ctx, row, 0.0, 1.0, xp[q], xt[q], 0.0, 1.0, 0.7, 99, xc[q])
        var o = xtc_ref(row, xp[q], xt[q], 99, xc[q])
        var bad = keep_diff(r[0], o[0])
        var fl = r[1][6] == 1.0
        if bad != 0 or fl != o[1]:
            print("FAIL xtc", name, "prob", xp[q], "thr", xt[q], "counter", xc[q], "set mismatches", bad, "fired dev/host", fl, o[1])
            fails += 1
        if o[1]:
            fired += 1
        else:
            not_fired += 1
    var dre: List[Float32] = [0.5, 0.5, 1.0]
    var dex: List[Float32] = [1.0, 2.0, 0.5]
    for q in range(len(dre)):
        var r = run_shape(ctx, row, 0.0, 1.0, 0.0, 0.1, dre[q], dex[q], 0.7, 7, 3)
        var td = dyn_ref(row, 0.7, dre[q], dex[q])
        var td_dev = r[1][5]
        var sc = Float32(0.7) / td_dev
        var bad = 0
        for i in range(VOCAB):
            if is_valid(row[i]):
                if r[0][i] != row[i] * sc:
                    bad += 1
        if not rel_ok(Float64(td_dev), td, 1e-4) or bad != 0:
            print("FAIL dyn", name, "range", dre[q], "exp", dex[q], "Td dev/host", td_dev, td, "scaled mismatches", bad)
            fails += 1
    var r = run_shape(ctx, row, 2.0, 0.95, 1.0, 0.05, 0.4, 1.5, 0.8, 5, 21)
    var h = row.copy()
    var ns = nsigma_ref(h, 2.0)
    h = apply_keep(h, ns[0])
    var ty = typical_ref(h, 0.95)
    h = apply_keep(h, ty[0])
    var xr = xtc_ref(h, 1.0, 0.05, 5, 21)
    h = apply_keep(h, xr[0])
    var td = dyn_ref(h, 0.8, 0.4, 1.5)
    var bad = keep_diff(r[0], xr[0])
    if bad != 0 or not rel_ok(Float64(r[1][5]), td, 1e-4) or r[1][4] != Float32(count_keep(xr[0])):
        var tdd = r[1][5]
        var nvd = r[1][4]
        var nvh = count_keep(xr[0])
        print("FAIL stack", name, "set mismatches", bad, "Td dev/host", tdd, td, "nvalid dev/host", nvd, nvh)
        fails += 1
    var off = run_shape(ctx, row, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.7, 7, 3)
    var offbad = 0
    for i in range(VOCAB):
        if off[0][i] != row[i]:
            offbad += 1
    for k in range(8):
        if off[1][k] != 0:
            offbad += 1
    if offbad != 0:
        print("FAIL off", name, offbad, "entries changed with every stage off")
        fails += 1


def add_checks(ctx: DeviceContext, row: List[Float32], mut fails: Int) raises:
    var ids_h = ctx.enqueue_create_host_buffer[DType.int32](SAMP_CAP)
    var vals_h = ctx.enqueue_create_host_buffer[DType.float32](SAMP_CAP)
    var np_h = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    var ids = List[Int32]()
    var vals = List[Float32]()
    var pairs_i: List[Int32] = [5, 100, 7, Int32(VOCAB - 1), Int32(VOCAB + 5), 4242, 31337]
    var pairs_v: List[Float32] = [2.5, -3.0, -100.0, 1.0, 9.0, -99.5, 100.0]
    for k in range(len(pairs_i)):
        ids.append(pairs_i[k])
        vals.append(pairs_v[k])
        ids_h[k] = pairs_i[k]
        vals_h[k] = pairs_v[k]
    np_h[0] = Int32(len(ids))
    var ids_d = ctx.enqueue_create_buffer[DType.int32](SAMP_CAP)
    var vals_d = ctx.enqueue_create_buffer[DType.float32](SAMP_CAP)
    var np_d = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=ids_d, src_buf=ids_h)
    ctx.enqueue_copy(dst_buf=vals_d, src_buf=vals_h)
    ctx.enqueue_copy(dst_buf=np_d, src_buf=np_h)
    var xd = upload(ctx, row)
    ctx.enqueue_function[amar_logit_add[type_of(x_l), type_of(i_l), type_of(i_l), type_of(n_l)]](
        TileTensor(xd, x_l), TileTensor(ids_d, i_l), TileTensor(vals_d, i_l), TileTensor(np_d, n_l),
        Int32(VOCAB), Float32(-100.0), grid_dim=1, block_dim=ADD_THREADS,
    )
    var got = download(ctx, xd, VOCAB)
    var expect = row.copy()
    add_ref(expect, ids, vals, -100.0)
    var bad = 0
    var touched = 0
    for i in range(VOCAB):
        var same = (got[i] == expect[i]) or (not is_valid(got[i]) and not is_valid(expect[i]))
        if not same:
            bad += 1
        if not (expect[i] == row[i]):
            touched += 1
    if bad != 0 or touched != 6:
        print("FAIL add: mismatches", bad, "touched", touched, "(want 0 and 6: five adds and one ban, the id past the vocab ignored)")
        fails += 1
    var mutated = expect.copy()
    mutated[5] = mutated[5] + 0.001
    var caught = False
    for i in range(VOCAB):
        if got[i] != mutated[i] and is_valid(got[i]):
            caught = True
            break
    if not caught:
        print("FAIL add: known-bad case (mutated expected value) was not rejected, checker void")
        fails += 1


def lcg(mut s: UInt64) -> UInt64:
    s = s * 6364136223846793005 + 1442695040888963407
    return s >> 33


def dict_equal(a: Dict[Int, Float32], b: Dict[Int, Float32]) raises -> Bool:
    if len(a) != len(b):
        return False
    for e in a.items():
        if e.key not in b or b[e.key] != e.value:
            return False
    return True


def dry_case(hist: List[Int], brk: List[Bool], mult: Float64, base: Float64, allowed: Int, label: String, mut fails: Int, mut nonempty: Int) raises:
    var s = default_sample_params()
    s.dry_multiplier = mult
    s.dry_base = base
    s.dry_allowed_length = allowed
    var ids = List[Int]()
    var vals = List[Float32]()
    dry_pairs(hist, brk, s, ids, vals)
    var got = Dict[Int, Float32]()
    for i in range(len(ids)):
        got[ids[i]] = vals[i]
    var ref_d = dry_pairs_ref(hist, brk, mult, base, allowed)
    if not dict_equal(got, ref_d) or len(got) != len(ids):
        print("FAIL dry", label, "mult", mult, "base", base, "allowed", allowed, ": host", len(got), "pairs vs oracle", len(ref_d))
        fails += 1
    if len(ref_d) > 0:
        nonempty += 1
        var mutd = Dict[Int, Float32]()
        var first = True
        for e in ref_d.items():
            mutd[e.key] = e.value * (Float32(1.01) if first else Float32(1.0))
            first = False
        if dict_equal(got, mutd):
            print("FAIL dry", label, ": known-bad case (changed penalty) was not rejected, checker void")
            fails += 1


def dry_checks(mut fails: Int) raises:
    var z = z_array([1, 2, 1, 2, 1])
    var want: List[Int] = [5, 0, 3, 0, 1]
    for i in range(5):
        if z[i] != want[i]:
            print("FAIL z_array at", i, z[i], "want", want[i])
            fails += 1
    var nonempty = 0
    var seed = UInt64(77)
    var params_m: List[Float64] = [0.8, 1.5, 0.5]
    var params_b: List[Float64] = [1.75, 2.0, 1.1]
    var params_a: List[Int] = [2, 3, 1]
    for c in range(40):
        var vocab = 6 + Int(lcg(seed) % 10)
        var n = 20 + Int(lcg(seed) % 180)
        var hist = List[Int]()
        var brk = List[Bool]()
        for _ in range(n):
            hist.append(Int(lcg(seed) % UInt64(vocab)))
        if c % 3 == 0 and n > 12:
            for k in range(8):
                hist[n - 1 - k] = hist[n // 2 - k]
        for _ in range(n):
            brk.append(lcg(seed) % 9 == 0 and c % 2 == 1)
        for p in range(3):
            dry_case(hist, brk, params_m[p], params_b[p], params_a[p], "random" + String(c), fails, nonempty)
    var toks = List[Int]()
    with open("bench/mtp-prompts/p07-json.tokens", "r") as f:
        var txt = f.read()
        for part in txt.split():
            toks.append(Int(atol(String(part))))
    var hist = toks.copy()
    for k in range(min(40, len(toks))):
        hist.append(toks[k])
    var brk = List[Bool]()
    for t in hist:
        brk.append(t % 11 == 0)
    dry_case(hist, brk, 0.8, 1.75, 2, "prompt-p07", fails, nonempty)
    dry_case(hist, brk, 1.0, 2.0, 4, "prompt-p07-len4", fails, nonempty)
    if nonempty < 20:
        print("FAIL dry: only", nonempty, "cases produced penalties, the generator is too weak")
        fails += 1
    var s = default_sample_params()
    s.logit_bias_ids = [5, 9, 12]
    s.logit_bias_vals = [Float64(2.0), Float64(-100.0), Float64(-60.0)]
    var di: List[Int] = [5, 12, 30]
    var dv: List[Float32] = [-1.0, -50.0, -2.0]
    var ids = List[Int32]()
    var vals = List[Float32]()
    merge_pairs(s, di, dv, 100, ids, vals)
    var okm = len(ids) == 4 and ids[0] == 5 and vals[0] == 1.0 and ids[1] == 9 and vals[1] == -100.0 and ids[2] == 12 and vals[2] == -100.0 and ids[3] == 30 and vals[3] == -2.0
    if not okm:
        print("FAIL merge_pairs: got", len(ids), "entries")
        fails += 1
    var di2: List[Int] = [20, 21, 22]
    var ids2 = List[Int32]()
    var vals2 = List[Float32]()
    merge_pairs(s, di2, dv, 4, ids2, vals2)
    if len(ids2) != 4 or ids2[3] != 21 or vals2[3] != -50.0:
        print("FAIL merge_pairs cap: kept", len(ids2), "entries, want 3 bias + the largest DRY penalty (token 21)")
        fails += 1
    var brk_bytes: List[UInt8] = [10, 10]
    var brs: List[String] = ["\n", ":"]
    var no_bytes: List[UInt8] = [65, 66]
    if not token_has_breaker(brk_bytes, brs) or token_has_breaker(no_bytes, brs):
        print("FAIL token_has_breaker")
        fails += 1
    if shape_word(SH_BIAS | SH_TYPICAL) != "bias,typical" or shape_word(0) != "":
        print("FAIL shape_word:", shape_word(SH_BIAS | SH_TYPICAL))
        fails += 1


def ww_mode(ctx: DeviceContext, row: List[Float32]) raises:
    # Capture harness (bench/feat/sample/ww.sh): WWR copies of one real row, one workgroup each, so the traced WGP gets
    # work; the 12th dispatch of each kernel is the one rocprofv3 traces. The row is re-uploaded before every launch.
    var h = ctx.enqueue_create_host_buffer[DType.float32](WWR * VOCAB)
    ctx.synchronize()
    for r in range(WWR):
        for i in range(VOCAB):
            h[r * VOCAB + i] = row[i]
    var d = ctx.enqueue_create_buffer[DType.float32](WWR * VOCAB)
    var sd = ctx.enqueue_create_buffer[DType.float32](8 * WWR)
    var ids_d = ctx.enqueue_create_buffer[DType.int32](SAMP_CAP)
    var vals_d = ctx.enqueue_create_buffer[DType.float32](SAMP_CAP)
    var np_d = ctx.enqueue_create_buffer[DType.int32](1)
    var ids_h = ctx.enqueue_create_host_buffer[DType.int32](SAMP_CAP)
    var vals_h = ctx.enqueue_create_host_buffer[DType.float32](SAMP_CAP)
    var np_h = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    for k in range(256):
        ids_h[k] = Int32(k * 17 + 3)
        vals_h[k] = Float32(k % 7) - 3.0
    np_h[0] = 256
    ctx.enqueue_copy(dst_buf=ids_d, src_buf=ids_h)
    ctx.enqueue_copy(dst_buf=vals_d, src_buf=vals_h)
    ctx.enqueue_copy(dst_buf=np_d, src_buf=np_h)
    for it in range(14):
        ctx.enqueue_copy(dst_buf=d, src_buf=h)
        ctx.synchronize()
        ctx.enqueue_function[amar_logit_shape[type_of(xw_l), type_of(sw_l)]](
            TileTensor(d, xw_l), TileTensor(sd, sw_l), Int32(VOCAB), Float32(2.0), Float32(0.9), Float32(1.0), Float32(0.05), Float32(0.5), Float32(1.0), Float32(0.7), UInt64(5), UInt64(21),
            grid_dim=WWR, block_dim=SAMP_THREADS,
        )
        ctx.synchronize()
        ctx.enqueue_copy(dst_buf=d, src_buf=h)
        ctx.synchronize()
        ctx.enqueue_function[amar_logit_add[type_of(xw_l), type_of(i_l), type_of(i_l), type_of(n_l)]](
            TileTensor(d, xw_l), TileTensor(ids_d, i_l), TileTensor(vals_d, i_l), TileTensor(np_d, n_l),
            Int32(VOCAB), Float32(-100.0), grid_dim=WWR, block_dim=ADD_THREADS,
        )
        ctx.synchronize()
    print("ww harness: 14 launches of amar_logit_shape and amar_logit_add over", WWR, "rows")


def main() raises:
    comptime assert has_accelerator(), "Requires a GPU"
    var ctx = DeviceContext()
    var rows = List[List[Float32]]()
    var names = List[String]()
    var real = 0
    var dir = ".work/feat/sample/rows"
    try:
        var files = listdir(dir)
        for a in range(1, len(files)):
            var key = files[a]
            var q = a
            while q > 0 and files[q - 1] > key:
                files[q] = files[q - 1]
                q -= 1
            files[q] = key
        for f in files:
            var nm = String(f)
            if nm.byte_length() > 4 and nm.endswith(".bin"):
                var r = load_row(dir + "/" + nm)
                if len(r) == VOCAB:
                    rows.append(r^)
                    names.append(nm)
                    real += 1
    except:
        pass
    if real < 3 and getenv("LS_SYNTH_OK", "0") != "1":
        print("FAIL: only", real, "real logits rows in", dir, "(bench/feat/sample/mkrows.sh makes them); LS_SYNTH_OK=1 runs synthetic rows as UNVERIFIED")
        exit(1)
    rows.append(synthetic_row(1234))
    names.append("synthetic-1")
    rows.append(synthetic_row(99))
    names.append("synthetic-2")
    print("rows:", real, "real,", len(rows) - real, "synthetic, VOCAB", VOCAB)
    if getenv("LS_WW", "0") == "1":
        ww_mode(ctx, rows[0])
        return
    var fails = 0
    var removed = 0
    var fired = 0
    var not_fired = 0
    for r in range(len(rows)):
        row_checks(ctx, names[r], rows[r], fails, removed, fired, not_fired)
    add_checks(ctx, rows[0], fails)
    softcap_check(ctx, fails)
    dry_checks(fails)
    if removed == 0:
        print("FAIL: top_n_sigma removed no token on any row: the stage is inert")
        fails += 1
    if fired == 0 or not_fired == 0:
        print("FAIL: xtc fired", fired, "times and held", not_fired, "times: the table must hit both")
        fails += 1
    var good = rows[0].copy()
    var o = nsigma_ref(good, 1.0)
    var flipped = o[0].copy()
    var fi = 0
    while fi < VOCAB and flipped[fi]:
        fi += 1
    if fi < VOCAB:
        flipped[fi] = True
        if keep_diff(apply_keep(good, o[0]), flipped) == 0:
            print("FAIL: known-bad case (flipped mask entry) was not rejected, mask checker void")
            fails += 1
    if rel_ok(1.01, 1.0, 1e-4):
        print("FAIL: known-bad case (Td off by 1 percent) was not rejected, tolerance checker void")
        fails += 1
    if fails > 0:
        print("FAIL:", fails, "checks failed")
        exit(1)
    if real < 3:
        print("PASS (UNVERIFIED: no real rows)")
    else:
        print("PASS: logit_shape and samplers match the oracles on", real, "real rows and 2 synthetic rows; known-bad cases rejected; xtc fired", fired, "held", not_fired, "; sigma removed", removed, "entries in all")
