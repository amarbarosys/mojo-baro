"""Kernel tests of the spark features lane (kernels/spark_feat.mojo, serve/kv_evict.mojo) on real bytes.

Real KV: the BARO_SP_BYTES dump of a one-shot spark engine run (K and V rows of every position, layer and head, f32), loaded
into a paged cache. Real activations and weights: rows of token_embd.weight (f32, entry 0 of the pack). Each checker runs once on
its true input and once on a known-bad input it must reject.
Build (profile dir first): mojo build kernels/test_spark_feat.mojo -I PROFILEDIR -I . -I kernels -I serve -o OUT
Run:  BARO_TEST_KV=dump.bin BARO_TEST_PACK=PACKDIR OUT   prints PASS or FAIL <step>: <reason> (exit 1)
"""
from std.math import ceildiv, exp, sqrt, abs
from std.os import getenv
from std.sys import exit
from max.gpu.host import DeviceContext
from attn import KVT, KVPAGE, KVPAD
from profile import H, FFN, VOCAB, N_LAYERS, ATTN_SCALE, HD, NQH, NKVH
from spark_feat import amar_lora_apply, amar_attn_score_logits, amar_attn_score, amar_kv_gather, amar_kv_scatter, LORA_BLOCK, SCORE_BLOCK
from kv_evict import evict_select, EV_SNAP, EV_RECENT, EV_RANDOM

comptime f32 = DType.float32
comptime KVHSTR = KVPAGE * HD + KVPAD
comptime QDIM = NQH * HD


def fail(step: String, why: String):
    print("FAIL " + step + ": " + why)
    exit(1)


def close(got: Float32, want: Float64, floor: Float64) -> Bool:
    var d = abs(Float64(got) - want)
    var ulp = abs(want) * 1.2e-7
    return d <= 4.0 * ulp + floor


def rnd(mut st: UInt64) -> Float64:
    st ^= st << 13
    st ^= st >> 7
    st ^= st << 17
    return Float64(Int(st >> 11)) / Float64(1 << 53) * 2.0 - 1.0


def read_f32(path: String, offset: Int, n: Int) raises -> List[Float32]:
    var f = open(path, "r")
    _ = f.seek(offset)
    var b = f.read_bytes(n * 4)
    if len(b) != n * 4:
        raise Error("short read of " + path)
    var out = List[Float32](length=n, fill=0)
    var dst = out.unsafe_ptr().bitcast[UInt8]()
    for i in range(n * 4):
        dst[i] = b[i]
    return out^


def test_lora[ADT: DType](ctx: DeviceContext, emb_path: String, n_in: Int, n_out: Int, rank: Int, scale: Float32, tag: String) raises:
    var st = UInt64(0x1234567 + n_in + rank)
    var x32 = read_f32(emb_path, (1000 + n_in) * H * 4, H) if n_in <= H else List[Float32](length=n_in, fill=0)
    var xs = List[Float32](length=n_in, fill=0)
    for i in range(n_in):
        xs[i] = x32[i % len(x32)] if n_in <= H else Float32(rnd(st))
    var xd = ctx.enqueue_create_buffer[ADT](n_in)
    var xh = ctx.enqueue_create_host_buffer[ADT](n_in)
    for i in range(n_in):
        xh[i] = xs[i].cast[ADT]()
        xs[i] = xh[i].cast[f32]()
    ctx.enqueue_copy(dst_buf=xd, src_buf=xh)
    var ad = ctx.enqueue_create_buffer[f32](rank * n_in)
    var ah = ctx.enqueue_create_host_buffer[f32](rank * n_in)
    var bd = ctx.enqueue_create_buffer[f32](n_out * rank)
    var bh = ctx.enqueue_create_host_buffer[f32](n_out * rank)
    var yd = ctx.enqueue_create_buffer[f32](n_out)
    var yh = ctx.enqueue_create_host_buffer[f32](n_out)
    for i in range(rank * n_in):
        ah[i] = Float32(rnd(st) / sqrt(Float64(n_in)))
    for i in range(n_out * rank):
        bh[i] = Float32(rnd(st) / sqrt(Float64(rank)))
    for i in range(n_out):
        yh[i] = Float32(rnd(st))
    ctx.enqueue_copy(dst_buf=ad, src_buf=ah)
    ctx.enqueue_copy(dst_buf=bd, src_buf=bh)
    ctx.enqueue_copy(dst_buf=yd, src_buf=yh)
    ctx.synchronize()
    ctx.enqueue_function[amar_lora_apply[ADT]](
        Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=Int(xd.unsafe_ptr())),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ad.unsafe_ptr())),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(bd.unsafe_ptr())),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(yd.unsafe_ptr())),
        Int32(n_in), Int32(n_out), Int32(rank), scale, grid_dim=ceildiv(n_out, LORA_BLOCK), block_dim=LORA_BLOCK,
    )
    var yg = ctx.enqueue_create_host_buffer[f32](n_out)
    ctx.enqueue_copy(dst_buf=yg, src_buf=yd)
    ctx.synchronize()
    var t = List[Float64](length=rank, fill=0)
    for j in range(rank):
        var a: Float64 = 0
        for i in range(n_in):
            a += Float64(ah[j * n_in + i]) * Float64(xs[i])
        t[j] = a
    var bad = 0
    var bad_known = 0
    for o in range(n_out):
        var acc: Float64 = 0
        var mag: Float64 = 0
        for j in range(rank):
            acc += Float64(bh[o * rank + j]) * t[j]
            mag += abs(Float64(bh[o * rank + j]) * t[j])
        var want = Float64(yh[o]) + Float64(scale) * acc
        var floor = Float64(scale) * mag * 1.9e-6 + 1e-30
        if not close(yg[o], want, floor):
            bad += 1
        var wrong = Float64(yh[o]) + Float64(scale) * 1.001 * acc
        if not close(yg[o], wrong, floor):
            bad_known += 1
    if bad != 0:
        fail("lora " + tag, String(bad) + " of " + String(n_out) + " rows differ from the f64 reference")
    if scale != 0 and bad_known < n_out // 2:
        fail("lora " + tag, "known-bad reference (scale x 1.001) accepted on " + String(n_out - bad_known) + " rows")
    print("PASS lora " + tag + ": " + String(n_out) + " rows vs f64 reference, known-bad (scale x 1.001) rejected on " + String(bad_known) + " rows")


def main() raises:
    var kv_path = getenv("BARO_TEST_KV", "")
    var packdir = getenv("BARO_TEST_PACK", "")
    if kv_path == "" or packdir == "":
        fail("env", "BARO_TEST_KV (BARO_SP_BYTES dump) and BARO_TEST_PACK are required")
    var emb_path = packdir + "/pack.bin"
    var ctx = DeviceContext()
    var rows_bytes = N_LAYERS * NKVH * 2 * HD * 4
    var fsize = 0
    with open(kv_path, "r") as f:
        fsize = len(f.read_bytes())
    var tv = (fsize - VOCAB * 4 - H * 4) // rows_bytes
    if tv < 24 or tv * rows_bytes + VOCAB * 4 + H * 4 != fsize:
        fail("kv dump", "size " + String(fsize) + " is not a whole number of positions (tv " + String(tv) + ")")
    var raw = read_f32(kv_path, 0, tv * N_LAYERS * NKVH * 2 * HD)
    var pages = ceildiv(tv, KVPAGE)
    var pool = pages * N_LAYERS * NKVH * KVHSTR
    var kc = ctx.enqueue_create_buffer[KVT](pool)
    var vc = ctx.enqueue_create_buffer[KVT](pool)
    var kh = ctx.enqueue_create_host_buffer[KVT](pool)
    var vh = ctx.enqueue_create_host_buffer[KVT](pool)
    for i in range(pool):
        kh[i] = 0
        vh[i] = 0
    for t in range(tv):
        for li in range(N_LAYERS):
            for hh in range(NKVH):
                var o = (((t // KVPAGE) * N_LAYERS + li) * NKVH + hh) * KVHSTR + (t % KVPAGE) * HD
                var s = (((t * N_LAYERS + li) * NKVH + hh) * 2) * HD
                for d in range(HD):
                    kh[o + d] = raw[s + d].cast[KVT]()
                    vh[o + d] = raw[s + HD + d].cast[KVT]()
    ctx.enqueue_copy(dst_buf=kc, src_buf=kh)
    ctx.enqueue_copy(dst_buf=vc, src_buf=vh)
    var tab_h = ctx.enqueue_create_host_buffer[DType.int32](pages)
    for i in range(pages):
        tab_h[i] = Int32(i)
    var tab = ctx.enqueue_create_buffer[DType.int32](pages)
    ctx.enqueue_copy(dst_buf=tab, src_buf=tab_h)
    ctx.synchronize()
    var kcp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(kc.unsafe_ptr()))
    var vcp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(vc.unsafe_ptr()))

    var st = UInt64(0xC0FFEE)
    var nk = tv * 2 // 3
    var keep = List[Int]()
    var left = nk
    for t in range(tv):
        var rem = tv - t
        if left > 0 and (rnd(st) * 0.5 + 0.5) * Float64(rem) < Float64(left):
            keep.append(t)
            left -= 1
    nk = len(keep)

    # attention score on the real K rows: q of head h = the K row of kv head h // (NQH / NKVH), position (7 h) mod tv, layer 3
    var lay = 3 % N_LAYERS
    var q = ctx.enqueue_create_buffer[f32](QDIM)
    var qh = ctx.enqueue_create_host_buffer[f32](QDIM)
    for h in range(NQH):
        var kvh = h // (NQH // NKVH)
        var t = (7 * h + 1) % tv
        var o = (((t // KVPAGE) * N_LAYERS + lay) * NKVH + kvh) * KVHSTR + (t % KVPAGE) * HD
        for d in range(HD):
            qh[h * HD + d] = kh[o + d].cast[f32]()
    ctx.enqueue_copy(dst_buf=q, src_buf=qh)
    var stride = tv + 8
    var w = ctx.enqueue_create_buffer[f32](NQH * stride)
    var sums = ctx.enqueue_create_buffer[f32](NQH)
    var score = ctx.enqueue_create_buffer[f32](stride)
    var sh = ctx.enqueue_create_host_buffer[f32](stride)
    for i in range(stride):
        sh[i] = 0
    ctx.enqueue_copy(dst_buf=score, src_buf=sh)
    ctx.synchronize()
    for rep in range(2):
        ctx.enqueue_function[amar_attn_score_logits[N_LAYERS, HD, NQH, NKVH]](
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(q.unsafe_ptr())), kcp, tab.unsafe_ptr(),
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(w.unsafe_ptr())), Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sums.unsafe_ptr())),
            Int32(tv), Int32(stride), ATTN_SCALE, Int32(lay), grid_dim=NQH, block_dim=SCORE_BLOCK)
        ctx.enqueue_function[amar_attn_score[NQH]](
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(w.unsafe_ptr())), Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sums.unsafe_ptr())),
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(score.unsafe_ptr())), Int32(tv), Int32(stride), grid_dim=ceildiv(tv, SCORE_BLOCK), block_dim=SCORE_BLOCK)
    ctx.enqueue_copy(dst_buf=sh, src_buf=score)
    ctx.synchronize()
    var bad = 0
    var bad_known = 0
    var maxrel: Float64 = 0
    var wref = List[Float64](length=NQH * tv, fill=0)
    for h in range(NQH):
        var kvh = h // (NQH // NKVH)
        var m: Float64 = -1e300
        for t in range(tv):
            var o = (((t // KVPAGE) * N_LAYERS + lay) * NKVH + kvh) * KVHSTR + (t % KVPAGE) * HD
            var a: Float64 = 0
            for d in range(HD):
                a += Float64(qh[h * HD + d]) * Float64(kh[o + d])
            wref[h * tv + t] = a * Float64(ATTN_SCALE)
            m = max(m, wref[h * tv + t])
        var z: Float64 = 0
        for t in range(tv):
            wref[h * tv + t] = exp(wref[h * tv + t] - m)
            z += wref[h * tv + t]
        for t in range(tv):
            wref[h * tv + t] /= z
    for t in range(tv):
        var best: Float64 = 0
        for h in range(NQH):
            best = max(best, wref[h * tv + t])
        maxrel = max(maxrel, abs(Float64(sh[t]) - 2.0 * best) / (2.0 * best + 1e-30))
        if not close(sh[t], 2.0 * best, 1e-4 * best + 1e-12):
            bad += 1
        if not close(sh[t], 1.0 * best, 1e-4 * best + 1e-12):
            bad_known += 1
    if bad != 0:
        fail("attn score", String(bad) + " of " + String(tv) + " slots differ from the f64 attention reference (two accumulated steps)")
    if bad_known < tv // 2:
        fail("attn score", "known-bad reference (one step instead of two) accepted on " + String(tv - bad_known) + " slots")
    print("PASS attn score: " + String(tv) + " slots, " + String(NQH) + " heads, layer " + String(lay) + " vs f64 reference (max relative error " + String(maxrel) + ", bar 1e-4: f32 logit sums and exp), known-bad (one step) rejected on " + String(bad_known) + " slots")

    # compaction: every layer, byte equal to the host gather
    var keep_h = ctx.enqueue_create_host_buffer[DType.int32](nk)
    for j in range(nk):
        keep_h[j] = Int32(keep[j])
    var keep_d = ctx.enqueue_create_buffer[DType.int32](nk)
    ctx.enqueue_copy(dst_buf=keep_d, src_buf=keep_h)
    var scratch = ctx.enqueue_create_buffer[KVT](2 * NKVH * nk * HD)
    ctx.synchronize()
    for li in range(N_LAYERS):
        ctx.enqueue_function[amar_kv_gather[N_LAYERS, HD, NKVH]](
            kcp, vcp, tab.unsafe_ptr(), Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(keep_d.unsafe_ptr())),
            Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(scratch.unsafe_ptr())), Int32(nk), Int32(li), grid_dim=(NKVH, 2, nk), block_dim=HD)
        ctx.enqueue_function[amar_kv_scatter[N_LAYERS, HD, NKVH]](
            kcp, vcp, tab.unsafe_ptr(), Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(scratch.unsafe_ptr())), Int32(nk), Int32(li), grid_dim=(NKVH, 2, nk), block_dim=HD)
    var kg = ctx.enqueue_create_host_buffer[KVT](pool)
    var vg = ctx.enqueue_create_host_buffer[KVT](pool)
    ctx.enqueue_copy(dst_buf=kg, src_buf=kc)
    ctx.enqueue_copy(dst_buf=vg, src_buf=vc)
    ctx.synchronize()
    var diff = 0
    var diff_known = 0
    for li in range(N_LAYERS):
        for hh in range(NKVH):
            for j in range(nk):
                var dst = (((j // KVPAGE) * N_LAYERS + li) * NKVH + hh) * KVHSTR + (j % KVPAGE) * HD
                var src = (((keep[j] // KVPAGE) * N_LAYERS + li) * NKVH + hh) * KVHSTR + (keep[j] % KVPAGE) * HD
                var src_bad = (((min(keep[j] + 1, tv - 1) // KVPAGE) * N_LAYERS + li) * NKVH + hh) * KVHSTR + (min(keep[j] + 1, tv - 1) % KVPAGE) * HD
                var row_bad = False
                var row_known = False
                for d in range(HD):
                    if kg[dst + d] != kh[src + d] or vg[dst + d] != vh[src + d]:
                        row_bad = True
                    if kg[dst + d] != kh[src_bad + d] or vg[dst + d] != vh[src_bad + d]:
                        row_known = True
                if row_bad:
                    diff += 1
                if row_known:
                    diff_known += 1
    if diff != 0:
        fail("kv compact", String(diff) + " rows of " + String(N_LAYERS * NKVH * nk) + " differ from the host gather")
    if diff_known < (N_LAYERS * NKVH * nk) // 2:
        fail("kv compact", "known-bad reference (keep + 1) accepted")
    print("PASS kv compact: " + String(tv) + " -> " + String(nk) + " slots, " + String(N_LAYERS * NKVH * nk) + " (layer, head, row) K and V rows byte equal to the host gather, known-bad (keep + 1) rejected on " + String(diff_known))

    # lora apply: q (H -> QDIM) and down (FFN -> H) shaped, ranks 1, 5, 16, 64, f32 and bf16 activations, scale 1 and 0.5
    test_lora[DType.float32](ctx, emb_path, H, QDIM, 16, 1.0, "q f32 r16")
    test_lora[DType.float32](ctx, emb_path, FFN, H, 64, 0.5, "down f32 r64")
    test_lora[DType.float32](ctx, emb_path, H, QDIM, 5, 1.0, "q f32 r5")
    test_lora[DType.float32](ctx, emb_path, H, H, 1, 1.0, "o f32 r1")
    test_lora[DType.bfloat16](ctx, emb_path, H, QDIM, 16, 1.0, "q bf16 r16")
    test_lora[DType.float32](ctx, emb_path, H, QDIM, 16, 0.0, "q f32 r16 scale0")

    # selection: sinks, recent quarter, planted heavy hitters
    var n = 400
    var sc = List[Float32](length=n, fill=0.01)
    var planted = List[Int]()
    planted.append(57)
    planted.append(133)
    planted.append(250)
    for p in planted:
        sc[p] = 5.0
    var snap = evict_select(sc, n, 100, 4, EV_SNAP, UInt64(1))
    var rec = evict_select(sc, n, 100, 4, EV_RECENT, UInt64(1))
    var rnd1 = evict_select(sc, n, 100, 4, EV_RANDOM, UInt64(7))
    var rnd2 = evict_select(sc, n, 100, 4, EV_RANDOM, UInt64(7))
    var rnd3 = evict_select(sc, n, 100, 4, EV_RANDOM, UInt64(8))
    for pol in range(3):
        var sel = snap.copy() if pol == 0 else (rec.copy() if pol == 1 else rnd1.copy())
        if len(sel) != 100:
            fail("select", "policy " + String(pol) + " kept " + String(len(sel)) + " rows, budget 100")
        for i in range(1, len(sel)):
            if sel[i] <= sel[i - 1]:
                fail("select", "keep list not strictly ascending")
        for i in range(4):
            if sel[i] != i:
                fail("select", "sink " + String(i) + " missing")
        if sel[len(sel) - 1] != n - 1:
            fail("select", "newest row missing")
    for p in planted:
        var in_snap = False
        var in_rec = False
        for x in snap:
            if x == p:
                in_snap = True
        for x in rec:
            if x == p:
                in_rec = True
        if not in_snap:
            fail("select", "snap dropped planted heavy hitter " + String(p))
        if in_rec:
            fail("select", "recent kept planted heavy hitter " + String(p) + " (known-bad checker input must be rejected as recent)")
    var same = True
    for i in range(len(rnd1)):
        if rnd1[i] != rnd2[i]:
            same = False
    var differ = False
    for i in range(len(rnd1)):
        if rnd1[i] != rnd3[i]:
            differ = True
    if not same or not differ:
        fail("select", "random policy must repeat for one seed and change with the seed")
    var rec_quarter = 0
    for x in snap:
        if x >= n - 25:
            rec_quarter += 1
    if rec_quarter != 25:
        fail("select", "snap kept " + String(rec_quarter) + " of the newest 25 rows")
    print("PASS select: ascending, sinks, newest quarter, snap keeps 3 planted heavy hitters, recent drops them (known-bad rejected), random repeats per seed")
    print("PASS")
