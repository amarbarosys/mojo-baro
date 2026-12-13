# One decode step for m distinct sequences on a dense pack (BARO_SEQS > 2,
# docs/design/multi-session-serve.md). Row r is the sequence whose slot view is
# views[r], at position pos[r] (its token at pos[r] in, its next token at
# pos[r] + 1 out). Kernels that only see a row's own activations run once over
# the m rows on b's scratch; the ones that read a sequence's position, KV table
# or recurrent state (embed, rope, KV append, attention, conv + gates, delta,
# argmax) run per row with m = 1, exactly as step_window's m = 1 decode does,
# so a row's ids do not depend on which rows share its step.
from std.math import ceildiv
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, TensorLayout, row_major
from registry import *
from window import WindowBufs, gemm_w, row_f32, tens_f32, tens_bf16, tok_line, is_attn
from dattn import dattn_nsplit, dattn_split_body, dattn_combine_body
from ssm import amar_ssm_delta_step
from max.gpu import block_idx, thread_idx
from sample import SAMP_THREADS
from serve_proto import SampleParams
from gemv_kq import amar_gemv_kq_rows, GT_Q4K, GT_Q6K
from fuse import amar_fuse_stats, amar_fuse_rows, amar_fuse_bias, amar_fuse_vote, FUSE_MAX
from prefill_rows import kq_gemm_lds


# ---- row-batched launches (BARO_ROWS_BATCH, default 1) -------------------------------------------------------
# The per-row kernels (embed, rope, KV append, attention, conv + gates, delta, argmax) ran once per row with m = 1:
# about 100 launches per row per step, 3.1 ms of each extra row (docs/design/multi-session-serve.md). Each wrapper
# takes the row from block_idx.z and a per-row descriptor (D, DSTRIDE int64 per row), builds that row's views and
# calls the SAME kernel function with the arguments the m = 1 launch had, so a row's arithmetic and ids do not
# change; the wrapped kernels read only block_idx.x / .y (dattn: its body takes explicit indices, window row 0).
comptime DSTRIDE = 8  # toks addr, kvtab addr, conv addr, sstate addr, pos, ring, dns (0 = short attention), argmax
comptime PATT_ROW = NQH * (MEGA_G // NKVH) * (HD + 2)  # one row's split-attention partials (harness p_ffn_d sizing)
comptime DPtr = MutPointer[Scalar[DType.int64], MutAnyOrigin]


@always_inline
def _dv(D: DPtr, r: Int, k: Int) -> Int:
    return Int(D[unsafe_offset=r * DSTRIDE + k])


@always_inline
def _i32p(a: Int) -> MutPointer[Scalar[DType.int32], MutAnyOrigin]:
    return UnsafePointer[Scalar[DType.int32], MutAnyOrigin](unsafe_from_address=a)


@always_inline
def _f32p(a: Int) -> MutPointer[Scalar[f32], MutAnyOrigin]:
    return UnsafePointer[Scalar[f32], MutAnyOrigin](unsafe_from_address=a)


def embed_rows_k(Table: TileTensor[bf16, type_of(emb_layout), MutAnyOrigin], X: TileTensor[f32, type_of(xm_layout), MutAnyOrigin], D: DPtr):
    var r = Int(block_idx.z)
    embed_k(Table, TileTensor(X.ptr.unsafe_offset(r * H), xm_layout), TileTensor(_i32p(_dv(D, r, 0)), toks_layout), Int32(_dv(D, r, 4)), Int32(H))


def rope_q_rows_k(X: TileTensor[f32, type_of(qm_layout), MutAnyOrigin], D: DPtr):
    var r = Int(block_idx.z)
    rope_q(TileTensor(X.ptr.unsafe_offset(r * ATT), qm_layout), Int32(_dv(D, r, 4)), Int32(NQH))


def rope_k_rows_k(X: TileTensor[f32, type_of(kvm_layout), MutAnyOrigin], D: DPtr):
    var r = Int(block_idx.z)
    rope_k(TileTensor(X.ptr.unsafe_offset(r * KV), kvm_layout), Int32(_dv(D, r, 4)), Int32(NKVH))


def append_rows_k(Cache: TileTensor[KVT, type_of(cache_layout), MutAnyOrigin], New: TileTensor[f32, type_of(kvm_layout), MutAnyOrigin], D: DPtr, att_i: Int32):
    var r = Int(block_idx.z)
    append_k(Cache, TileTensor(New.ptr.unsafe_offset(r * KV), kvm_layout), _i32p(_dv(D, r, 1)), Int32(_dv(D, r, 4)), att_i)


def att_rows_k(
    Q: TileTensor[f32, type_of(qm_layout), MutAnyOrigin], Kc: TileTensor[KVT, type_of(cache_layout), MutAnyOrigin],
    Vc: TileTensor[KVT, type_of(cache_layout), MutAnyOrigin], O: TileTensor[f32, type_of(qm_layout), MutAnyOrigin], D: DPtr, att_i: Int32,
):
    var r = Int(block_idx.z)
    if _dv(D, r, 6) != 0:
        return
    att_k(TileTensor(Q.ptr.unsafe_offset(r * ATT), qm_layout), Kc, Vc, TileTensor(O.ptr.unsafe_offset(r * ATT), qm_layout),
          _i32p(_dv(D, r, 1)), Int32(_dv(D, r, 4) + 1), Float32(0.0625), att_i)


def datt_rows_k(
    Q: TileTensor[f32, type_of(qm_layout), MutAnyOrigin], Kc: TileTensor[KVT, type_of(cache_layout), MutAnyOrigin],
    Vc: TileTensor[KVT, type_of(cache_layout), MutAnyOrigin], O: TileTensor[f32, type_of(qm_layout), MutAnyOrigin],
    Pg: TileTensor[f32, type_of(p_att_layout), MutAnyOrigin], D: DPtr, att_i: Int32,
):
    var r = Int(block_idx.z)
    var dns = _dv(D, r, 6)
    if dns == 0 or Int(block_idx.y) >= dns:
        return
    var O_ = TileTensor(O.ptr.unsafe_offset(r * ATT), qm_layout)
    dattn_split_body[HD, NQH, NKVH, KVT, N_ATT, DATT_NLD, False](
        TileTensor(Q.ptr.unsafe_offset(r * ATT), qm_layout), Kc, Vc, O_, TileTensor(Pg.ptr.unsafe_offset(r * PATT_ROW), p_att_layout),
        _i32p(_dv(D, r, 1)), Int(block_idx.x), Int(block_idx.y), 0, dns, _dv(D, r, 4) + 1, Float32(0.0625), Int(att_i), Int(thread_idx.x))


def dcomb_rows_k(Pg: TileTensor[f32, type_of(p_att_layout), MutAnyOrigin], O: TileTensor[f32, type_of(qm_layout), MutAnyOrigin], D: DPtr):
    var r = Int(block_idx.z)
    var dns = _dv(D, r, 6)
    if dns <= 1:
        return
    var O_ = TileTensor(O.ptr.unsafe_offset(r * ATT), qm_layout)
    dattn_combine_body[HD, MEGA_G](TileTensor(Pg.ptr.unsafe_offset(r * PATT_ROW), p_att_layout), O_, Int(block_idx.x), dns, Int(thread_idx.x))


def conv_rows_k(
    Qkv: TileTensor[f32, type_of(qfm_layout), MutAnyOrigin], Cw: TileTensor[f32, type_of(cw_layout), MutAnyOrigin],
    Conv: TileTensor[f32, type_of(convm_layout), MutAnyOrigin], Pa: TileTensor[f32, type_of(p_32), MutAnyOrigin],
    Pb: TileTensor[f32, type_of(p_32), MutAnyOrigin], Eg: TileTensor[f32, type_of(g32m_layout), MutAnyOrigin],
    Beta: TileTensor[f32, type_of(g32m_layout), MutAnyOrigin], SsmA: TileTensor[f32, type_of(g32_layout), MutAnyOrigin],
    DtB: TileTensor[f32, type_of(g32_layout), MutAnyOrigin], D: DPtr, ssm_i: Int32,
):
    var r = Int(block_idx.z)
    convl2g_k(TileTensor(Qkv.ptr.unsafe_offset(r * QF), qfm_layout), TileTensor(_f32p(_dv(D, r, 2)), csall_layout), Cw,
              TileTensor(Conv.ptr.unsafe_offset(r * CONV), convm_layout), TileTensor(Pa.ptr.unsafe_offset(r * NH_V), p_32),
              TileTensor(Pb.ptr.unsafe_offset(r * NH_V), p_32), TileTensor(Eg.ptr.unsafe_offset(r * NH_V), g32m_layout),
              TileTensor(Beta.ptr.unsafe_offset(r * NH_V), g32m_layout), SsmA, DtB, Int32(_dv(D, r, 5)), ssm_i, Int32(SLOTS), Int32(1))


def delta_rows_k(
    Conv: TileTensor[f32, type_of(convm_layout), MutAnyOrigin], Eg: TileTensor[f32, type_of(g32m_layout), MutAnyOrigin],
    Beta: TileTensor[f32, type_of(g32m_layout), MutAnyOrigin], O: TileTensor[f32, type_of(om_layout), MutAnyOrigin], D: DPtr, ssm_i: Int32,
):
    var r = Int(block_idx.z)
    amar_ssm_delta_step[1, type_of(ssall_layout), type_of(convm_layout), type_of(g32m_layout), type_of(om_layout)](
        TileTensor(_f32p(_dv(D, r, 3)), ssall_layout), TileTensor(Conv.ptr.unsafe_offset(r * CONV), convm_layout),
        TileTensor(Eg.ptr.unsafe_offset(r * NH_V), g32m_layout), TileTensor(Beta.ptr.unsafe_offset(r * NH_V), g32m_layout),
        TileTensor(O.ptr.unsafe_offset(r * INNER), om_layout), Int32(_dv(D, r, 5)), ssm_i, Int32(SLOTS))


def argmax_rows_k(L: TileTensor[f32, type_of(vm_layout), MutAnyOrigin], D: DPtr):
    var r = Int(block_idx.z)
    if _dv(D, r, 7) == 0:
        return
    argmax_k(TileTensor(L.ptr.unsafe_offset(r * VOCAB), vm_layout), TileTensor(_i32p(_dv(D, r, 0)), toks_layout), Int32(VOCAB), Int32(_dv(D, r, 4) + 1))


def tok_gather_k(D: DPtr, Out: MutPointer[Scalar[DType.int32], MutAnyOrigin], m: Int32):
    # every row's new token (toks[pos + 1]) into one buffer: one copy to the host instead of m
    var r = Int(thread_idx.x)
    if r < Int(m):
        Out[unsafe_offset=r] = _i32p(_dv(D, r, 0))[unsafe_offset=_dv(D, r, 4) + 1]


def gemm_rows[
    N: Int, K: Int, AL: TensorLayout, PL: TensorLayout
](
    ctx: DeviceContext, A: TileTensor[bf16, AL, MutAnyOrigin], wbuf: DeviceBuffer[DType.uint8], o: Int, kind: Int,
    P: TileTensor[f32, PL, MutAnyOrigin], m: Int, rows_gemv: Bool,
) raises:
    # K-quant weights: one launch reads each weight row once for all m activation rows (amar_gemv_kq_rows,
    # byte-equal per row to the m = 1 kernel, kernels/test_gemv_kq_rows.mojo); P row r at r * N, as gemm_kq.
    if not rows_gemv or (kind != GT_Q4K and kind != GT_Q6K):
        gemm_w[N, K](ctx, A, wbuf, o, kind, P, m)
        return
    # BARO_ROWS_WMMA_MIN=N (default 0 = off; measured no gain, 11/20 docs differ vs 2/20 noise): m >= N rows through the K-quant LDS WMMA GEMM (weights decoded in staging,
    # read once for all rows, instruction count flat in m; the row GEMV's per-row VALU stops scaling past m = 4,
    # gpu-kernels inference.md #1). WMMA sums in another order than the m = 1 GEMV: its own agreement gate.
    comptime if (N == 32 or N % 128 == 0) and K % 256 == 0:
        var wmin = atol(getenv("BARO_ROWS_WMMA_MIN", "0"))
        if wmin > 0 and m >= wmin:
            var c2 = TileTensor(UnsafePointer[Scalar[f32], MutAnyOrigin](unsafe_from_address=Int(P.ptr)), row_major[MROWS, N]())
            kq_gemm_lds[N, K, False](ctx, A, Int(wbuf.unsafe_ptr()) + o, kind, c2, m)
            return
    comptime a_l = row_major[MROWS, K]()
    comptime c_l = row_major[MROWS * N]()
    var a = TileTensor(DeviceBuffer[bf16](ctx, UnsafePointer[Scalar[bf16], MutAnyOrigin](unsafe_from_address=Int(A.ptr)), MROWS * K, owning=False), a_l)
    var c = TileTensor(DeviceBuffer[f32](ctx, UnsafePointer[Scalar[f32], MutAnyOrigin](unsafe_from_address=Int(P.ptr)), MROWS * N, owning=False), c_l)
    var w = wbuf.unsafe_ptr().unsafe_offset(o)
    if kind == GT_Q4K:
        ctx.enqueue_function[amar_gemv_kq_rows[GT_Q4K, MROWS, type_of(a_l), type_of(c_l)]](
            a, w, c, Int32(N), Int32(K), Int32(m), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
    else:
        ctx.enqueue_function[amar_gemv_kq_rows[GT_Q6K, MROWS, type_of(a_l), type_of(c_l)]](
            a, w, c, Int32(N), Int32(K), Int32(m), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)


comptime fz_l = row_major[MROWS, VOCAB]()
comptime fs_l = row_major[3 * FUSE_MAX]()


def fuse_rows_step(ctx: DeviceContext, b: WindowBufs, samples: List[SampleParams], m: Int) raises -> List[Int]:
    # Rows of one fuse_group are adjacent (engine fuse_order); the first is the leader. The group's
    # log-probs are combined into the leader's logits row (kernels/fuse.mojo), the leader draws, the
    # caller copies that token to the other members.
    var lead = List[Int](length=m, fill=0)
    var r = 0
    while r < m:
        lead[r] = r
        var g = samples[r].fuse_group
        var e = r + 1
        while g > 0 and e < m and samples[e].fuse_group == g:
            lead[e] = r
            e += 1
        if g > 0:
            var rv = SIMD[DType.int32, FUSE_MAX](0)
            var wv = SIMD[DType.float32, FUSE_MAX](0)
            for j in range(e - r):
                rv[j] = Int32(r + j)
                wv[j] = Float32(samples[r + j].fuse_w)
            var X = TileTensor(b.logits_d, fz_l)
            var S = TileTensor(b.p_32_d, fs_l)
            # Item 9 (lane features): each member's FIXED random logit bias before the statistics; scale 0 skips
            # the launch, so a request without psv_scale leaves the rows untouched.
            var sv = SIMD[DType.float32, FUSE_MAX](0)
            var kv = SIMD[DType.uint64, FUSE_MAX](0)
            var psv = False
            for j in range(e - r):
                sv[j] = Float32(samples[r + j].psv_scale)
                kv[j] = samples[r + j].psv_seed
                psv = psv or samples[r + j].psv_scale > 0
            if psv:
                ctx.enqueue_function[amar_fuse_bias[type_of(fz_l)]](X, rv, sv, kv, Int32(VOCAB), grid_dim=(ceildiv(VOCAB, 256), e - r), block_dim=256)
            ctx.enqueue_function[amar_fuse_stats[type_of(fz_l), type_of(fs_l)]](X, S, rv, Int32(VOCAB), grid_dim=e - r, block_dim=SAMP_THREADS)
            if samples[r].fuse_mode == 4:
                ctx.enqueue_function[amar_fuse_vote[type_of(fz_l), type_of(fs_l)]](X, S, rv, Int32(e - r), Int32(VOCAB), grid_dim=1, block_dim=SAMP_THREADS)
            else:
                ctx.enqueue_function[amar_fuse_rows[type_of(fz_l), type_of(fs_l)]](
                    X, S, rv, wv, Int32(e - r), Int32(VOCAB), Int32(samples[r].fuse_mode), Float32(samples[r].fuse_alpha), Float32(0.1),
                    grid_dim=ceildiv(VOCAB, 256), block_dim=256)
        r = e
    return lead^


def step_rows(
    ctx: DeviceContext, mut b: WindowBufs, views: List[WindowBufs], pos: List[Int], ring: List[Int],
    ids: List[Int], att_split: Int, samples: List[SampleParams],
) raises:
    var m = len(views)
    var rows_gemv = getenv("BARO_ROWS_GEMV", "1") == "1"
    if m < 1 or m > MROWS:
        raise Error("step_rows: m = " + String(m) + " outside 1.." + String(MROWS))
    var batch = getenv("BARO_ROWS_BATCH", "1") == "1"
    var nofuse = True
    for r in range(m):
        if samples[r].fuse_group > 0:
            nofuse = False
    # per-row descriptor for the row-batched wrappers (DSTRIDE layout above); dns = the row's OWN split count
    var Dd = ctx.enqueue_create_buffer[DType.int64](MROWS * DSTRIDE)
    var Gd = ctx.enqueue_create_buffer[DType.int32](MROWS)
    var Dh = ctx.enqueue_create_host_buffer[DType.int64](MROWS * DSTRIDE)
    var maxd = 0
    if batch:
        ctx.synchronize()
        for r in range(m):
            var dns = 0
            if pos[r] + 1 > att_split:
                dns = dattn_nsplit[HD, DATT_NLD, NKVH](pos[r] + 1, 1, MEGA_G)
                maxd = max(maxd, dns)
            var o = r * DSTRIDE
            Dh[o + 0] = Int64(Int(views[r].toks_d.unsafe_ptr()))
            Dh[o + 1] = Int64(Int(views[r].kvtab_d.unsafe_ptr()))
            Dh[o + 2] = Int64(Int(views[r].convstate_d.unsafe_ptr()))
            Dh[o + 3] = Int64(Int(views[r].sstate_d.unsafe_ptr()))
            Dh[o + 4] = Int64(pos[r])
            Dh[o + 5] = Int64(ring[r])
            Dh[o + 6] = Int64(dns)
            Dh[o + 7] = Int64(1 if samples[r].temperature <= 0 else 0)
        ctx.enqueue_copy(dst_buf=Dd, src_buf=Dh)
    var Dp = Dd.unsafe_ptr()
    var Xm = row_f32(ctx, b.x_d, 0, MROWS * H, xm_layout)
    var CurBm = TileTensor(b.curb_d, xm_layout)
    var Embd = tens_bf16(ctx, b.wbuf, b.off[0], VOCAB * H, emb_layout)
    if batch:
        ctx.enqueue_function[embed_rows_k](Embd, Xm, Dp, grid_dim=(ceildiv(H, 256), 1, m), block_dim=256)
    else:
        for r in range(m):
            ctx.enqueue_function[embed_k](
                Embd, row_f32(ctx, b.x_d, r * H, H, xm_layout), TileTensor(views[r].toks_d, toks_layout), Int32(pos[r]), Int32(H),
                grid_dim=(ceildiv(H, 256), 1), block_dim=256,
            )
    var w = 1
    var ssm_i = 0
    var att_i = 0
    for layer in range(N_LAYERS):
        ctx.enqueue_function[rmsc_k](Xm, tens_f32(ctx, b.wbuf, b.off[w], H, h_layout), CurBm, Int32(H), Float32(1e-6), grid_dim=m, block_dim=256)
        if is_attn(layer):
            var Qn = tens_f32(ctx, b.wbuf, b.off[w + 4], HD, hd_layout)
            var Kn = tens_f32(ctx, b.wbuf, b.off[w + 5], HD, hd_layout)
            var Pqf = TileTensor(b.p_qf_d, p_qf)
            var Pkv = TileTensor(b.p_kv_d, p_kv)
            var Ph = TileTensor(b.p_h_d, p_h)
            var Qfm = TileTensor(b.qf_d, qfm_layout)
            var Q = TileTensor(b.q_d, qm_layout)
            var Gate = TileTensor(b.gate_d, attflat_layout)
            var Kc = TileTensor(DeviceBuffer[KVT](ctx, b.kc_d.unsafe_ptr(), b.kvpool, owning=False), cache_layout)
            var Vc = TileTensor(DeviceBuffer[KVT](ctx, b.vc_d.unsafe_ptr(), b.kvpool, owning=False), cache_layout)
            gemm_rows[QF, H](ctx, CurBm, b.wbuf, b.off[w + 1], b.kind[w + 1], Pqf, m, rows_gemv)
            ctx.enqueue_function[r_qf](Pqf, Qfm, Int32(m), Int32(QF), grid_dim=ceildiv(m * QF, 256), block_dim=256)
            gemm_rows[KV, H](ctx, CurBm, b.wbuf, b.off[w + 2], b.kind[w + 2], Pkv, m, rows_gemv)
            ctx.enqueue_function[r_kv](Pkv, TileTensor(b.k_d, kvm_flat), Int32(m), Int32(KV), grid_dim=ceildiv(m * KV, 256), block_dim=256)
            gemm_rows[KV, H](ctx, CurBm, b.wbuf, b.off[w + 3], b.kind[w + 3], Pkv, m, rows_gemv)
            ctx.enqueue_function[r_kv](Pkv, TileTensor(b.v_d, kvm_flat), Int32(m), Int32(KV), grid_dim=ceildiv(m * KV, 256), block_dim=256)
            ctx.enqueue_function[split_k](Qfm, Q, Gate, grid_dim=(NQH, m), block_dim=HD)
            ctx.enqueue_function[hrms_q](Q, Qn, Float32(1e-6), grid_dim=m * NQH, block_dim=HD)
            ctx.enqueue_function[hrms_kv](TileTensor(b.k_d, kvm_layout), Kn, Float32(1e-6), grid_dim=m * NKVH, block_dim=HD)
            if batch:
                var Km = TileTensor(b.k_d, kvm_layout)
                var Vm = TileTensor(b.v_d, kvm_layout)
                var AOm = TileTensor(b.ao_d, qm_layout)
                ctx.enqueue_function[rope_q_rows_k](Q, Dp, grid_dim=(NQH, 1, m), block_dim=32)
                ctx.enqueue_function[rope_k_rows_k](Km, Dp, grid_dim=(NKVH, 1, m), block_dim=32)
                ctx.enqueue_function[append_rows_k](Kc, Km, Dp, Int32(att_i), grid_dim=(NKVH, 1, m), block_dim=HD)
                ctx.enqueue_function[append_rows_k](Vc, Vm, Dp, Int32(att_i), grid_dim=(NKVH, 1, m), block_dim=HD)
                ctx.enqueue_function[att_rows_k](Q, Kc, Vc, AOm, Dp, Int32(att_i), grid_dim=(NQH, 1, m), block_dim=HD)
                if maxd > 0:
                    var Pab = TileTensor(b.p_ffn_d, p_att_layout)
                    ctx.enqueue_function[datt_rows_k](Q, Kc, Vc, AOm, Pab, Dp, Int32(att_i), grid_dim=(NKVH, maxd, m), block_dim=ROW_THREADS)
                    if maxd > 1:
                        ctx.enqueue_function[dcomb_rows_k](Pab, AOm, Dp, grid_dim=(NQH, 1, m), block_dim=ROW_THREADS)
            for r in range(m if not batch else 0):
                var Qr = row_f32(ctx, b.q_d, r * ATT, ATT, qm_layout)
                var Kr = row_f32(ctx, b.k_d, r * KV, KV, kvm_layout)
                var Vr = row_f32(ctx, b.v_d, r * KV, KV, kvm_layout)
                var Aor = row_f32(ctx, b.ao_d, r * ATT, ATT, qm_layout)
                var tab = views[r].kvtab_d.unsafe_ptr()
                ctx.enqueue_function[rope_q](Qr, Int32(pos[r]), Int32(NQH), grid_dim=(NQH, 1), block_dim=32)
                ctx.enqueue_function[rope_k](Kr, Int32(pos[r]), Int32(NKVH), grid_dim=(NKVH, 1), block_dim=32)
                ctx.enqueue_function[append_k](Kc, Kr, tab, Int32(pos[r]), Int32(att_i), grid_dim=(NKVH, 1), block_dim=HD)
                ctx.enqueue_function[append_k](Vc, Vr, tab, Int32(pos[r]), Int32(att_i), grid_dim=(NKVH, 1), block_dim=HD)
                if pos[r] + 1 > att_split:
                    var dns = dattn_nsplit[HD, DATT_NLD, NKVH](pos[r] + 1, 1, MEGA_G)
                    var Pa = TileTensor(b.p_ffn_d, p_att_layout)
                    ctx.enqueue_function[datt_k](Qr, Kc, Vc, Aor, Pa, tab, Int32(pos[r] + 1), Int32(dns), Float32(0.0625), Int32(att_i), grid_dim=(NKVH, dns, 1), block_dim=ROW_THREADS)
                    if dns > 1:
                        ctx.enqueue_function[dcomb_k](Pa, Aor, Int32(dns), grid_dim=NQH, block_dim=ROW_THREADS)
                else:
                    ctx.enqueue_function[att_k](Qr, Kc, Vc, Aor, tab, Int32(pos[r] + 1), Float32(0.0625), Int32(att_i), grid_dim=(NQH, 1), block_dim=HD)
            ctx.enqueue_function[gmul_k](TileTensor(b.ao_d, attflat_layout), Gate, TileTensor(b.resb_d, attflat_layout), Int32(m * ATT), grid_dim=ceildiv(m * ATT, 256), block_dim=256)
            gemm_rows[H, ATT](ctx, TileTensor(b.resb_d, attm_layout), b.wbuf, b.off[w + 6], b.kind[w + 6], Ph, m, rows_gemv)
            ctx.enqueue_function[r_add](Ph, Xm, Int32(m), Int32(H), grid_dim=ceildiv(m * H, 256), block_dim=256)
            att_i += 1
            w += 7
        else:
            var Cw = tens_f32(ctx, b.wbuf, b.off[w + 5], CONV * 4, cw_layout)
            var SsmA = tens_f32(ctx, b.wbuf, b.off[w + 6], NH_V, g32_layout)
            var DtB = tens_f32(ctx, b.wbuf, b.off[w + 7], NH_V, g32_layout)
            var Nw = tens_f32(ctx, b.wbuf, b.off[w + 8], SSTATE, n128_layout)
            var Ph = TileTensor(b.p_h_d, p_h)
            var ZmOld = TileTensor(b.z_d, xmi_layout)
            var ResBmOld = TileTensor(b.resb_d, xmi_layout)
            gemm_rows[CONV, H](ctx, CurBm, b.wbuf, b.off[w + 1], b.kind[w + 1], TileTensor(b.p_qf_d, p_qf), m, rows_gemv)
            gemm_rows[INNER, H](ctx, CurBm, b.wbuf, b.off[w + 2], b.kind[w + 2], TileTensor(b.p_h_d, p_hi), m, rows_gemv)
            gemm_rows[NH_V, H](ctx, CurBm, b.wbuf, b.off[w + 3], b.kind[w + 3], TileTensor(b.p_32_d, p_32), m, rows_gemv)
            gemm_rows[NH_V, H](ctx, CurBm, b.wbuf, b.off[w + 4], b.kind[w + 4], TileTensor(b.p_32b_d, p_32), m, rows_gemv)
            ctx.enqueue_function[r_qf](TileTensor(b.p_qf_d, p_qf), TileTensor(b.qkv_d, qfm_layout), Int32(m), Int32(CONV), grid_dim=ceildiv(m * CONV, 256), block_dim=256)
            ctx.enqueue_function[r_hi](TileTensor(b.p_h_d, p_hi), ZmOld, Int32(m), Int32(INNER), grid_dim=ceildiv(m * INNER, 256), block_dim=256)
            if batch:
                var Cvm = TileTensor(b.conv_d, convm_layout)
                var Egm = TileTensor(b.eg_d, g32m_layout)
                var Btm = TileTensor(b.beta_d, g32m_layout)
                ctx.enqueue_function[conv_rows_k](
                    TileTensor(b.qkv_d, qfm_layout), Cw, Cvm, TileTensor(b.p_32_d, p_32), TileTensor(b.p_32b_d, p_32), Egm, Btm,
                    SsmA, DtB, Dp, Int32(ssm_i), grid_dim=(CONV_GATE_BLOCKS, 1, m), block_dim=256)
                ctx.enqueue_function[delta_rows_k](Cvm, Egm, Btm, TileTensor(b.so_d, om_layout), Dp, Int32(ssm_i), grid_dim=(NH_V, 1, m), block_dim=SSTATE)
            for r in range(m if not batch else 0):
                var Pab = row_f32(ctx, b.p_32_d, r * NH_V, SPLITK * SM * NH_V - r * NH_V, p_32)
                var Pab2 = row_f32(ctx, b.p_32b_d, r * NH_V, SPLITK * SM * NH_V - r * NH_V, p_32)
                var Qkvr = row_f32(ctx, b.qkv_d, r * QF, QF, qfm_layout)
                var Convr = row_f32(ctx, b.conv_d, r * CONV, CONV, convm_layout)
                var Egr = row_f32(ctx, b.eg_d, r * NH_V, NH_V, g32m_layout)
                var Betar = row_f32(ctx, b.beta_d, r * NH_V, NH_V, g32m_layout)
                var Sor = row_f32(ctx, b.so_d, r * INNER, INNER, om_layout)
                ctx.enqueue_function[convl2g_k](Qkvr, row_f32(ctx, views[r].convstate_d, 0, SLOTS * CONV_SLOT, csall_layout), Cw, Convr, Pab, Pab2, Egr, Betar, SsmA, DtB, Int32(ring[r]), Int32(ssm_i), Int32(SLOTS), Int32(1), grid_dim=CONV_GATE_BLOCKS, block_dim=256)
                delta_dispatch(ctx, row_f32(ctx, views[r].sstate_d, 0, SLOTS * SSM_SLOT, ssall_layout), Convr, Egr, Betar, Sor, Int32(ring[r]), Int32(ssm_i), Int32(SLOTS), 1)
            ctx.enqueue_function[gated_k](TileTensor(b.so_d, om_layout), ZmOld, Nw, ResBmOld, Int32(m), grid_dim=NH_V, block_dim=SSTATE)
            gemm_rows[H, INNER](ctx, ResBmOld, b.wbuf, b.off[w + 9], b.kind[w + 9], Ph, m, rows_gemv)
            ctx.enqueue_function[r_add](Ph, Xm, Int32(m), Int32(H), grid_dim=ceildiv(m * H, 256), block_dim=256)
            ssm_i += 1
            w += 10
        ctx.enqueue_function[rmsc_k](Xm, tens_f32(ctx, b.wbuf, b.off[w], H, h_layout), CurBm, Int32(H), Float32(1e-6), grid_dim=m, block_dim=256)
        var Pg = TileTensor(b.p_ffn_d, p_ffn)
        var Pu = TileTensor(b.p_ffn2_d, p_ffn)
        var Ph2 = TileTensor(b.p_h_d, p_h)
        var FgBm = TileTensor(b.fgb_d, ffnm_layout)
        gemm_rows[FFN, H](ctx, CurBm, b.wbuf, b.off[w + 1], b.kind[w + 1], Pg, m, rows_gemv)
        gemm_rows[FFN, H](ctx, CurBm, b.wbuf, b.off[w + 2], b.kind[w + 2], Pu, m, rows_gemv)
        ctx.enqueue_function[r_swiglu](Pg, Pu, FgBm, Int32(m), Int32(FFN), grid_dim=ceildiv(m * FFN, 256), block_dim=256)
        gemm_rows[H, FFN](ctx, FgBm, b.wbuf, b.off[w + 3], b.kind[w + 3], Ph2, m, rows_gemv)
        ctx.enqueue_function[r_add](Ph2, Xm, Int32(m), Int32(H), grid_dim=ceildiv(m * H, 256), block_dim=256)
        w += 4
    ctx.enqueue_function[rmsc_k](Xm, tens_f32(ctx, b.wbuf, b.off[w], H, h_layout), CurBm, Int32(H), Float32(1e-6), grid_dim=m, block_dim=256)
    var Pv = TileTensor(b.p_v_d, p_v)
    gemm_rows[VOCAB, H](ctx, CurBm, b.wbuf, b.off[w + 1], b.kind[w + 1], Pv, m, rows_gemv)
    ctx.enqueue_function[r_head](Pv, TileTensor(b.logits_d, vm_layout), Int32(m), Int32(VOCAB), grid_dim=ceildiv(m * VOCAB, 256), block_dim=256)
    var SampTok = TileTensor(b.dtok_d, dtok_layout)
    var SampProb = TileTensor(b.hmax_d, dtok_layout)
    var lead = fuse_rows_step(ctx, b, samples, m)
    if batch and nofuse:
        # sampled rows keep their own launch (sample_row_k); greedy rows: one argmax launch, then one gather + copy
        for r in range(m):
            ref sp = samples[r]
            if sp.temperature > 0:
                ctx.enqueue_function[sample_row_k](
                    row_f32(ctx, b.logits_d, r * VOCAB, VOCAB, vm_layout), SampTok, SampProb, Int32(VOCAB), Float32(sp.temperature),
                    Int32(sp.top_k), Float32(sp.top_p), Float32(sp.min_p), sp.seed, UInt64(pos[r]), grid_dim=1, block_dim=SAMP_THREADS)
                ctx.enqueue_function[tokcp_k](SampTok, TileTensor(views[r].toks_d, toks_layout), Int32(0), Int32(pos[r] + 1), Int32(1), grid_dim=1, block_dim=32)
        ctx.enqueue_function[argmax_rows_k](TileTensor(b.logits_d, vm_layout), Dp, grid_dim=(1, 1, m), block_dim=256)
        ctx.enqueue_function[tok_gather_k](Dp, Gd.unsafe_ptr(), Int32(m), grid_dim=1, block_dim=32)
        ctx.enqueue_copy(dst_buf=b.stream_h.create_sub_buffer[DType.int32](0, m), src_buf=Gd.create_sub_buffer[DType.int32](0, m))
        ctx.synchronize()
        _ = Dh.unsafe_ptr()  # descriptor host/device buffers live until the step's work is done
        _ = Dd.unsafe_ptr()
        for r in range(m):
            print(tok_line(ids[r], Int(b.stream_h[r])))
        return
    for r in range(m):
        var Tr = TileTensor(views[r].toks_d, toks_layout)
        if lead[r] != r:
            ctx.enqueue_copy(
                dst_buf=DeviceBuffer[DType.int32](ctx, views[r].toks_d.unsafe_ptr().unsafe_offset(pos[r] + 1), 1, owning=False),
                src_buf=DeviceBuffer[DType.int32](ctx, views[lead[r]].toks_d.unsafe_ptr().unsafe_offset(pos[lead[r]] + 1), 1, owning=False))
            ctx.enqueue_copy(dst_buf=b.stream_h.create_sub_buffer[DType.int32](r, 1), src_buf=DeviceBuffer[DType.int32](ctx, views[r].toks_d.unsafe_ptr().unsafe_offset(pos[r] + 1), 1, owning=False))
            continue
        var Lr = row_f32(ctx, b.logits_d, r * VOCAB, VOCAB, vm_layout)
        ref sp = samples[r]
        if sp.temperature > 0:
            ctx.enqueue_function[sample_row_k](
                Lr, SampTok, SampProb, Int32(VOCAB), Float32(sp.temperature), Int32(sp.top_k), Float32(sp.top_p), Float32(sp.min_p),
                sp.seed, UInt64(pos[r]), grid_dim=1, block_dim=SAMP_THREADS)
            ctx.enqueue_function[tokcp_k](SampTok, Tr, Int32(0), Int32(pos[r] + 1), Int32(1), grid_dim=1, block_dim=32)
        else:
            ctx.enqueue_function[argmax_k](Lr, Tr, Int32(VOCAB), Int32(pos[r] + 1), grid_dim=1, block_dim=256)
        ctx.enqueue_copy(dst_buf=b.stream_h.create_sub_buffer[DType.int32](r, 1), src_buf=DeviceBuffer[DType.int32](ctx, views[r].toks_d.unsafe_ptr().unsafe_offset(pos[r] + 1), 1, owning=False))
    ctx.synchronize()
    for r in range(m):
        print(tok_line(ids[r], Int(b.stream_h[r])))
