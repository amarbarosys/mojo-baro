# DFlash2 block-diffusion drafter (lane-dflash2 D2c). Semantics: llama.cpp src/models/dflash.cpp graph<false>
# (injection + draft block), build_dflash2_conv, build_dflash2_selector; common/speculative.cpp (lattice walk).
#   inject(feat rows, positions): g = rmsnorm(fc @ feat, enc.output_norm); per layer K = rope(rmsnorm_head(Wk g)),
#                                 V = Wv g, written to ring cell pos % RING (latest write per position wins)
#   draft(anchor, pos0):          tokens [anchor, MASK x 7] at pos0 .. pos0 + 7, target token_embd; 5 non-causal SWA
#                                 layers (two-tap convs around attention and FFN); output_norm; target LM head;
#                                 top-16 per row; gate = selector_hidden @ h; lattice -> lat_h [NB, COLS]
# Activations enter every q8 GEMM as bf16 (gemm_q8 A); the ring and the residual stay f32. eps 1e-6.
from std.ffi import c_ssize_t, external_call
from std.math import ceildiv, sqrt
from std.collections import Dict
from std.time import perf_counter_ns
from std.os import getenv

from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from layout import TileTensor, TensorLayout, row_major

from model import VOCAB as _MODEL_VOCAB
from window import gemm_w, tens_f32, tens_bf16, tens_q8q, tens_q8s
from registry import quant_rows, gemm_q8dot, gemm_q8f
from matmul_skinny import amar_skinny_reduce, amar_skinny_reduce_swiglu_bf16, SM
from matmul_prefill_kq import amar_matmul_prefill_kq, amar_matmul_prefill_kq_coal
from matmul_prefill_lds import LDS_WAVES, LDS_THREADS
from gemv_kq import GT_Q4K, GT_Q6K
from mg_ops import mg_embed_kq_batch, mg_scale_softcap, mg_f32_to_bf16, MG_NT
from elementwise import amar_rmsnorm, amar_rmsnorm_cast, amar_embed_lookup_pos, EW_THREADS
from max.gpu import global_idx, block_idx
from std.memory import bitcast
from spark_kernels import amar_rope_plain
from dflash_kernels import amar_df_attn, amar_df_conv, amar_df_put, amar_df_lattice, amar_df_gather, amar_df_topk

from std.sys import is_defined as _is_defined
comptime DFLASH_35B = _is_defined["Q4X_35B"]()
comptime DFLASH_MUSE = _is_defined["DFLASH_MUSE"]()
comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime VOCAB = 202048 if DFLASH_MUSE else _MODEL_VOCAB
comptime DH = 6656 if DFLASH_MUSE else (2048 if DFLASH_35B else 5120)  # draft hidden = target hidden
comptime DNL = 5
comptime DNQH = 32 if (DFLASH_MUSE or not DFLASH_35B) else 16
comptime DNKVH = 8 if (DFLASH_MUSE or not DFLASH_35B) else 2
comptime DHD = 128
comptime DQ = DNQH * DHD
comptime DKV = DNKVH * DHD
comptime DFFN = 19968 if DFLASH_MUSE else (6144 if DFLASH_35B else 17408)
comptime DFEAT = 5 * DH  # target taps concatenated
comptime DGS = 16
comptime DDYN = 4 * DH // DGS  # [2 side, 2 tap, groups]
comptime RING = 4096
comptime SWA = 2048
comptime NB = 16 if DFLASH_MUSE else 8  # block_size: anchor + (NB-1) masks
comptime DSM = 16 if DFLASH_MUSE else SM
comptime TOPK = 16
comptime RANK = 256
comptime COLS = TOPK + TOPK * TOPK
comptime MASK = 201818 if DFLASH_MUSE else 248077
comptime FREQ = Float32(500000.0) if DFLASH_MUSE else Float32(1e7)
comptime EPS = Float32(1e-5) if DFLASH_MUSE else Float32(1e-6)
comptime LOGIT_SCALE = Float32(0.1961161345243454) if DFLASH_MUSE else Float32(1.0)
comptime SOFTCAP = Float32(20.0) if DFLASH_MUSE else Float32(0.0)
# per-layer tensor order in DFlash.lo
comptime LNAMES: Array[StaticString, 15] = [
    "attn_norm.weight", "attn_conv_proj.weight", "attn_conv_base", "attn_q.weight", "attn_k.weight",
    "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight", "ffn_norm.weight",
    "ffn_conv_proj.weight", "ffn_conv_base", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
]
comptime L_ANORM = 0
comptime L_ACP = 1
comptime L_ACB = 2
comptime L_Q = 3
comptime L_K = 4
comptime L_V = 5
comptime L_QN = 6
comptime L_KN = 7
comptime L_O = 8
comptime L_FNORM = 9
comptime L_FCP = 10
comptime L_FCB = 11
comptime L_G = 12
comptime L_U = 13
comptime L_D = 14


def tt[dt: DType, LT: TensorLayout](
    ctx: DeviceContext, b: DeviceBuffer[dt], o: Int, lt: LT
) -> TileTensor[dt, LT, MutAnyOrigin]:
    """TileTensor view of b at element offset o, shaped lt."""
    var v = DeviceBuffer[dt](ctx, b.unsafe_ptr().unsafe_offset(o), len(b) - o, owning=False)
    return rebind[TileTensor[dt, LT, MutAnyOrigin]](TileTensor(v, lt))


def ptr[dt: DType](b: DeviceBuffer[dt], o: Int = 0) -> Pointer[Scalar[dt], MutAnyOrigin]:
    return Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr().unsafe_offset(o)))


def wptr[dt: DType](w: DeviceBuffer[DType.uint8], byte_off: Int) -> Pointer[Scalar[dt], MutAnyOrigin]:
    return Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(w.unsafe_ptr()) + byte_off)


def read_index(dir: String) raises -> Dict[String, Tuple[String, Int, Int]]:
    """index.txt -> name: (dtype, byte offset, byte size)."""
    var d = Dict[String, Tuple[String, Int, Int]]()
    with open(dir + "/index.txt", "r") as f:
        for line in f.read().splitlines():
            var p = line.split(" ")
            if len(p) >= 4:
                d[String(p[0])] = (String(p[1]).lower(), Int(p[2]), Int(p[3]))
                continue
            var t = line.split("\t")
            if len(t) == 5:
                d[String(t[0])] = (String(t[1]).lower(), Int(t[3]), Int(t[4]))
            elif len(t) >= 4:
                d[String(t[0])] = (String(t[1]).lower(), Int(t[2]), Int(t[3]))
    return d^


def nbytes(dt: String, n: Int) raises -> Int:
    if dt == "f32":
        return n * 4
    if dt == "f16" or dt == "bf16":
        return n * 2
    if dt == "q8":
        return (n // 32) * 34
    return n


def dev_load(ctx: DeviceContext, path: String, offs: List[Int], sizes: List[Int]) raises -> DeviceBuffer[DType.uint8]:
    """Byte ranges [offs[t], offs[t] + sizes[t]) of path, back to back, in one device buffer."""
    var total = 0
    for s in sizes:
        total += s
    var d = ctx.enqueue_create_buffer[DType.uint8](total)
    comptime CH = 1 << 26
    var st = ctx.enqueue_create_host_buffer[DType.uint8](CH)
    var dst = 0
    with open(path, "r") as f:
        var fd = f._get_raw_fd()
        for t in range(len(offs)):
            var done = 0
            while done < sizes[t]:
                var want = min(CH, sizes[t] - done)
                ctx.synchronize()
                var got = 0
                while got < want:
                    var n = external_call["pread", c_ssize_t](
                        fd, st.unsafe_ptr().unsafe_offset(got), want - got, Int64(offs[t] + done + got)
                    )
                    if n <= 0:
                        raise Error("dflash: short read " + path)
                    got += Int(n)
                ctx.enqueue_copy(
                    dst_buf=DeviceBuffer[DType.uint8](ctx, d.unsafe_ptr().unsafe_offset(dst), want, owning=False),
                    src_buf=st.create_sub_buffer[DType.uint8](0, want),
                )
                done += want
                dst += want
    ctx.synchronize()
    return d^


comptime x_l = row_major[DSM, DH]()
comptime h_l = row_major[DH]()
comptime hd_l = row_major[DHD]()
comptime qh_l = row_major[DSM * DNQH, DHD]()
comptime kh_l = row_major[DSM * DNKVH, DHD]()
comptime k1_l = row_major[DNKVH, DHD]()
comptime ffn_l = row_major[DSM, DFFN]()
comptime pffn_l = row_major[1, DSM, DFFN]()
comptime v_l = row_major[DSM, VOCAB]()
comptime tok_l = row_major[DSM]()
comptime emb_l = row_major[VOCAB, DH]()
comptime rms_x = amar_rmsnorm[type_of(x_l), type_of(h_l), type_of(x_l)]
comptime rmsc_x = amar_rmsnorm_cast[type_of(x_l), type_of(h_l), type_of(x_l)]
comptime rms_q = amar_rmsnorm[type_of(qh_l), type_of(hd_l), type_of(qh_l)]
comptime rms_k = amar_rmsnorm[type_of(kh_l), type_of(hd_l), type_of(kh_l)]
comptime rope_q = amar_rope_plain[DHD, type_of(qh_l), NEOX=True]
comptime rope_k = amar_rope_plain[DHD, type_of(kh_l), NEOX=True]
comptime rope_k1 = amar_rope_plain[DHD, type_of(k1_l), NEOX=True]
comptime swiglu_b = amar_skinny_reduce_swiglu_bf16[type_of(pffn_l), type_of(ffn_l), 1]
comptime embed_d = amar_embed_lookup_pos[type_of(emb_l), type_of(x_l), type_of(tok_l)]

def amar_embed_lookup_pos_q8[
    OLayout: TensorLayout, KLayout: TensorLayout
](
    Table: UnsafePointer[UInt8, MutAnyOrigin],
    table_off: Int64,
    O: TileTensor[f32, OLayout, MutAnyOrigin],
    Toks: TileTensor[DType.int32, KLayout, MutAnyOrigin],
    pos: Int32,
    n: Int32,
):
    comptime assert O.flat_rank == 2 and KLayout.flat_rank == 1
    var idx = Int(global_idx.x)
    if idx >= Int(n):
        return
    var token = Int(rebind[Scalar[DType.int32]](Toks[Int(pos) + Int(block_idx.y)]))
    var row_bytes = (Int(n) // 32) * 34
    var bo = Int(table_off) + token * row_bytes + (idx // 32) * 34
    var p = Table + bo
    var lo = UInt16(p[0])
    var hi = UInt16(p[1])
    var bits = lo | (hi << 8)
    var sc = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](bits))[0].cast[DType.float32]()
    var q = Int8(p[2 + (idx % 32)].cast[DType.int8]())
    O[block_idx.y, idx] = O.ElementType(sc * Float32(Int(q)))
comptime attn_d = amar_df_attn[DHD, DNQH, DNKVH, RING, SWA]
comptime put_d = amar_df_put[DKV]
comptime gather_d = amar_df_gather[DH, DFEAT // DH, DSM]
comptime lat_d = amar_df_lattice[TOPK, RANK]
comptime topk_d = amar_df_topk[TOPK, 256]


struct DFlash(Movable):
    var dw: DeviceBuffer[DType.uint8]  # draft pack (all q8 matrices + f32 norms / conv bases)
    var lo: List[Int]  # byte offsets, layer l tensor j at lo[l * 15 + j] (LNAMES order)
    var fc: Int
    var enc_norm: Int
    var out_norm: Int
    var sel_h: Int
    var sel_s: Int
    var sel_p: Int
    var tw: DeviceBuffer[DType.uint8]  # target weights holding token_embd (bf16) and the LM head
    var emb_off: Int
    var emb_kind: Int  # 0=q8, 1=bf16
    var head_off: Int
    var head_kind: Int  # gemm_w kind: 1 q4, 0 q8
    var kr: DeviceBuffer[f32]  # [DNL, RING, DKV]
    var vr: DeviceBuffer[f32]
    var kpos: List[Int32]  # position held by each ring cell, -1 empty (host truth, uploaded per call)
    var kpos_d: DeviceBuffer[DType.int32]
    var featb: DeviceBuffer[bf16]  # [SM, DFEAT]
    var h: DeviceBuffer[f32]  # [SM, DH] residual (draft) / fc output (inject)
    var x0: DeviceBuffer[f32]  # [SM, DH] normed input of a conv
    var xb: DeviceBuffer[f32]  # [SM, DH] f32 GEMM input
    var dyn: DeviceBuffer[f32]  # [SM, DDYN]
    var q: DeviceBuffer[f32]  # [SM, DQ]
    var k: DeviceBuffer[f32]  # [SM, DKV]
    var v: DeviceBuffer[f32]
    var ao: DeviceBuffer[bf16]  # [SM, DQ]
    var o: DeviceBuffer[f32]  # [SM, DH]
    var p: DeviceBuffer[f32]  # GEMM partials [1, SM, n <= VOCAB]
    var p2: DeviceBuffer[f32]  # [1, SM, DFFN] (up)
    var fb: DeviceBuffer[bf16]  # [SM, DFFN]
    var logits: DeviceBuffer[f32]  # [SM, VOCAB]
    var gate: DeviceBuffer[f32]  # [SM, RANK]
    var cand: DeviceBuffer[DType.int32]  # [NB, TOPK]
    var unary: DeviceBuffer[f32]  # [NB, TOPK]
    var lat: DeviceBuffer[f32]  # [NB, COLS]
    var toks: DeviceBuffer[DType.int32]  # [SM]
    var cells: DeviceBuffer[DType.int32]  # [SM]
    var featb_h: HostBuffer[bf16]
    var lat_h: HostBuffer[f32]
    var toks_h: HostBuffer[DType.int32]
    var cells_h: HostBuffer[DType.int32]
    var kpos_h: HostBuffer[DType.int32]
    var dot: Bool  # BARO_DF_DOT (default 1): q8 draft GEMMs on the int8-dot kernel, activations quantized per 32
    var aq: DeviceBuffer[DType.int8]  # [SM, DFEAT] quantized A
    var asc: DeviceBuffer[DType.float16]  # [SM, DFEAT / 32]
    var prof: Bool  # BARO_DF_PROF=1: sync timers per draft stage (serialises the draft)
    var pt: List[Int]  # ns: embed, attn, ffn, head, select, inject; [6] = drafts
    var t0: Int

    def __init__(
        out self, ctx: DeviceContext, draft_dir: String, var tw: DeviceBuffer[DType.uint8], emb_off: Int,
        head_off: Int, head_kind: Int, emb_kind: Int = 1,
    ) raises:
        var ix = read_index(draft_dir)
        if not ix.__contains__("fc.weight"):
            var msg = "dflash: index parsed " + String(len(ix)) + " keys, missing fc.weight"
            raise Error(msg)
        var size = 0
        for e in ix.items():
            size = max(size, e.value[1] + nbytes(e.value[0], e.value[2]))
        self.dw = dev_load(ctx, draft_dir + "/pack.bin", [0], [size])
        var hf = ix.__contains__("hidden_norm.weight")
        self.lo = List[Int]()
        for l in range(DNL):
            comptime for j in range(15):
                comptime nm = LNAMES[j]
                var k = "blk." + String(l) + "." + nm
                if hf:
                    if nm == "attn_norm.weight":
                        k = "layers." + String(l) + ".input_layernorm.weight"
                    elif nm == "attn_conv_proj.weight":
                        k = "layers." + String(l) + ".attention_conv.kernel_projection.weight"
                    elif nm == "attn_conv_base":
                        k = "layers." + String(l) + ".attention_conv.base_kernel"
                    elif nm == "attn_q.weight":
                        k = "layers." + String(l) + ".self_attn.q_proj.weight"
                    elif nm == "attn_k.weight":
                        k = "layers." + String(l) + ".self_attn.k_proj.weight"
                    elif nm == "attn_v.weight":
                        k = "layers." + String(l) + ".self_attn.v_proj.weight"
                    elif nm == "attn_q_norm.weight":
                        k = "layers." + String(l) + ".self_attn.q_norm.weight"
                    elif nm == "attn_k_norm.weight":
                        k = "layers." + String(l) + ".self_attn.k_norm.weight"
                    elif nm == "attn_output.weight":
                        k = "layers." + String(l) + ".self_attn.o_proj.weight"
                    elif nm == "ffn_norm.weight":
                        k = "layers." + String(l) + ".post_attention_layernorm.weight"
                    elif nm == "ffn_conv_proj.weight":
                        k = "layers." + String(l) + ".mlp_conv.kernel_projection.weight"
                    elif nm == "ffn_conv_base":
                        k = "layers." + String(l) + ".mlp_conv.base_kernel"
                    elif nm == "ffn_gate.weight":
                        k = "layers." + String(l) + ".mlp.gate_proj.weight"
                    elif nm == "ffn_up.weight":
                        k = "layers." + String(l) + ".mlp.up_proj.weight"
                    elif nm == "ffn_down.weight":
                        k = "layers." + String(l) + ".mlp.down_proj.weight"
                if not ix.__contains__(k):
                    raise Error("dflash: missing tensor " + k)
                self.lo.append(ix[k][1])
        var kfc = "fc.weight"
        if not ix.__contains__(kfc):
            raise Error("dflash: missing tensor " + kfc)
        self.fc = ix[kfc][1]
        if hf:
            self.enc_norm = ix["hidden_norm.weight"][1]
            self.out_norm = ix["norm.weight"][1]
            self.sel_h = ix["candidate_selector.hidden_projection.weight"][1]
            self.sel_s = ix["candidate_selector.successor_codebook"][1]
            self.sel_p = ix["candidate_selector.predecessor_codebook"][1]
        else:
            self.enc_norm = ix["enc.output_norm.weight"][1]
            self.out_norm = ix["output_norm.weight"][1]
            self.sel_h = ix["selector_hidden.weight"][1]
            self.sel_s = ix["selector_successor.weight"][1]
            self.sel_p = ix["selector_predecessor.weight"][1]
        self.tw = tw^
        self.emb_off = emb_off
        self.emb_kind = emb_kind
        self.head_off = head_off
        self.head_kind = head_kind
        self.kr = ctx.enqueue_create_buffer[f32](DNL * RING * DKV)
        self.vr = ctx.enqueue_create_buffer[f32](DNL * RING * DKV)
        self.kpos = List[Int32](length=RING, fill=-1)
        self.kpos_d = ctx.enqueue_create_buffer[DType.int32](RING)
        _ = self.kr.enqueue_fill(Float32(0))
        _ = self.vr.enqueue_fill(Float32(0))
        _ = self.kpos_d.enqueue_fill(Int32(-1))
        self.featb = ctx.enqueue_create_buffer[bf16](DSM * DFEAT)
        self.h = ctx.enqueue_create_buffer[f32](DSM * DH)
        self.x0 = ctx.enqueue_create_buffer[f32](DSM * DH)
        self.xb = ctx.enqueue_create_buffer[f32](DSM * DH)
        self.dyn = ctx.enqueue_create_buffer[f32](DSM * DDYN)
        self.q = ctx.enqueue_create_buffer[f32](DSM * DQ)
        self.k = ctx.enqueue_create_buffer[f32](DSM * DKV)
        self.v = ctx.enqueue_create_buffer[f32](DSM * DKV)
        self.ao = ctx.enqueue_create_buffer[bf16](DSM * DQ)
        self.o = ctx.enqueue_create_buffer[f32](DSM * DH)
        self.p = ctx.enqueue_create_buffer[f32](DSM * VOCAB)
        self.p2 = ctx.enqueue_create_buffer[f32](DSM * DFFN)
        self.fb = ctx.enqueue_create_buffer[bf16](DSM * DFFN)
        self.logits = ctx.enqueue_create_buffer[f32](DSM * VOCAB)
        self.gate = ctx.enqueue_create_buffer[f32](DSM * RANK)
        self.cand = ctx.enqueue_create_buffer[DType.int32](NB * TOPK)
        self.unary = ctx.enqueue_create_buffer[f32](NB * TOPK)
        self.lat = ctx.enqueue_create_buffer[f32](NB * COLS)
        self.toks = ctx.enqueue_create_buffer[DType.int32](DSM)
        self.cells = ctx.enqueue_create_buffer[DType.int32](DSM)
        self.featb_h = ctx.enqueue_create_host_buffer[bf16](DSM * DFEAT)
        self.lat_h = ctx.enqueue_create_host_buffer[f32](NB * COLS)
        self.toks_h = ctx.enqueue_create_host_buffer[DType.int32](DSM)
        self.cells_h = ctx.enqueue_create_host_buffer[DType.int32](DSM)
        self.kpos_h = ctx.enqueue_create_host_buffer[DType.int32](RING)
        self.prof = getenv("BARO_DF_PROF", "0") == "1"
        self.dot = getenv("BARO_DF_DOT", "1") == "1"
        self.aq = ctx.enqueue_create_buffer[DType.int8](DSM * DFEAT)
        self.asc = ctx.enqueue_create_buffer[DType.float16](DSM * DFEAT // 32)
        self.pt = List[Int](length=7, fill=0)
        self.t0 = 0
        ctx.synchronize()
        for i in range(NB * COLS):
            self.lat_h[i] = 0
        ctx.enqueue_copy(dst_buf=self.lat, src_buf=self.lat_h)  # row 0 stays zero: the lattice kernel writes rows >= 1
        ctx.synchronize()

    def wl(self, l: Int, j: Int) -> Int:
        return self.lo[l * 15 + j]

    def proj[N: Int, K: Int](
        self, ctx: DeviceContext, a: DeviceBuffer[bf16], w: DeviceBuffer[DType.uint8], o: Int, kind: Int,
        c: DeviceBuffer[f32], m: Int,
    ) raises:
        """c[m, N] (f32, row stride N) = a[m, K] (bf16) @ W[N, K]^T."""
        comptime p_l = row_major[1, DSM, N]()
        comptime c_l = row_major[DSM, N]()
        self.gemm[N, K](ctx, a, w, o, kind, self.p, m)
        ctx.enqueue_function[amar_skinny_reduce[type_of(p_l), type_of(c_l), 1]](
            tt(ctx, self.p, 0, p_l), tt(ctx, c, 0, c_l), Int32(m), Int32(N),
            grid_dim=ceildiv(m * N, 256), block_dim=256,
        )

    def gemm[N: Int, K: Int](
        self, ctx: DeviceContext, a: DeviceBuffer[bf16], w: DeviceBuffer[DType.uint8], o: Int, kind: Int,
        p: DeviceBuffer[f32], m: Int,
    ) raises:
        """Partials p[0, m, N] of a[m, K] @ W[N, K]^T: q8 weights on the int8-dot kernel when dot is on, else gemm_w."""
        comptime a_l = row_major[DSM, K]()
        comptime p_l = row_major[1, DSM, N]()
        if kind == 0 and self.dot:
            comptime aq_l = row_major[DSM, K]()
            comptime as_l = row_major[DSM, K // 32]()
            var Aq = tt(ctx, self.aq, 0, aq_l)
            var As = tt(ctx, self.asc, 0, as_l)
            quant_rows(ctx, tt(ctx, a, 0, a_l), Aq, As, m, K)
            gemm_q8dot(
                ctx, Aq, As, tens_q8q(ctx, w, o, N * K, row_major[N, K]()), tens_q8s(ctx, w, o, N * K, row_major[N, K // 32]()),
                tt(ctx, p, 0, p_l), m, N, K,
            )
        else:
            gemm_w[N, K](ctx, tt(ctx, a, 0, a_l), w, o, kind, tt(ctx, p, 0, p_l), m)

    def gemmf[N: Int, K: Int](
        self, ctx: DeviceContext, a: DeviceBuffer[f32], w: DeviceBuffer[DType.uint8], o: Int, kind: Int,
        p: DeviceBuffer[f32], m: Int,
    ) raises:
        comptime a_l = row_major[DSM, K]()
        comptime p_l = row_major[1, DSM, N]()
        gemm_q8f(ctx, tt(ctx, a, 0, a_l), tens_q8q(ctx, w, o, N * K, row_major[N, K]()), tens_q8s(ctx, w, o, N * K, row_major[N, K // 32]()), tt(ctx, p, 0, p_l), m, N, K)

    def projf[N: Int, K: Int](
        self, ctx: DeviceContext, a: DeviceBuffer[f32], w: DeviceBuffer[DType.uint8], o: Int, kind: Int,
        c: DeviceBuffer[f32], m: Int,
    ) raises:
        comptime p_l = row_major[1, DSM, N]()
        comptime c_l = row_major[DSM, N]()
        self.gemmf[N, K](ctx, a, w, o, kind, self.p, m)
        ctx.enqueue_function[amar_skinny_reduce[type_of(p_l), type_of(c_l), 1]](
            tt(ctx, self.p, 0, p_l), tt(ctx, c, 0, c_l), Int32(m), Int32(N),
            grid_dim=ceildiv(m * N, 256), block_dim=256,
        )

    def put_kpos(mut self, pos: Int):
        self.kpos[pos % RING] = Int32(pos)

    def upload_kpos(mut self, ctx: DeviceContext) raises:
        for i in range(RING):
            self.kpos_h[i] = self.kpos[i]
        ctx.enqueue_copy(dst_buf=self.kpos_d, src_buf=self.kpos_h)

    def inject(
        mut self, ctx: DeviceContext, feat: Pointer[Float32, MutAnyOrigin], pos: List[Int],
        tap: Optional[DeviceBuffer[f32]] = None,
    ) raises:
        """Feature rows at positions pos[n] into every layer's ring: host f32 feat[n, DFEAT], or (tap given) window
        rows 0 .. n - 1 of the target taps, f32 [5, SM, DH] as window.mojo's tap_d holds them."""
        var ti = self.start(ctx)
        var n = len(pos)
        for c0 in range(0, n, DSM):
            var m = min(DSM, n - c0)
            ctx.synchronize()  # featb_h / cells_h free again
            if tap:
                ctx.enqueue_function[gather_d](
                    ptr(tap.value()), ptr(self.featb), Int32(c0), Int32(m), grid_dim=ceildiv(m * DFEAT, 256),
                    block_dim=256,
                )
            else:
                for i in range(m * DFEAT):
                    self.featb_h[i] = feat[c0 * DFEAT + i].cast[bf16]()
                ctx.enqueue_copy(dst_buf=self.featb, src_buf=self.featb_h)
            for r in range(m):
                self.cells_h[r] = Int32(pos[c0 + r] % RING)
                self.put_kpos(pos[c0 + r])
            ctx.enqueue_copy(dst_buf=self.cells, src_buf=self.cells_h)
            if getenv("BARO_DF_TRACE2", "0") == "1" and pos[c0] == 32:
                ctx.synchronize()
                var fb = ctx.enqueue_create_host_buffer[bf16](16 * 4)
                for r in range(16):
                    ctx.enqueue_copy(dst_buf=fb.create_sub_buffer[bf16](r * 4, 4), src_buf=self.featb.create_sub_buffer[bf16](r * DFEAT, 4))
                ctx.synchronize()
                for r in range(16):
                    print("dffeatb r", r, Float64(fb[r * 4].cast[f32]()), Float64(fb[r * 4 + 1].cast[f32]()), Float64(fb[r * 4 + 2].cast[f32]()), Float64(fb[r * 4 + 3].cast[f32]()))
            self.proj[DH, DFEAT](ctx, self.featb, self.dw, self.fc, 0, self.h, m)
            ctx.enqueue_function[rms_x](
                tt(ctx, self.h, 0, x_l), tens_f32(ctx, self.dw, self.enc_norm, DH, h_l), tt(ctx, self.xb, 0, x_l),
                Int32(DH), EPS, grid_dim=m, block_dim=EW_THREADS,
            )
            for l in range(DNL):
                self.projf[DKV, DH](ctx, self.xb, self.dw, self.wl(l, L_K), 0, self.k, m)
                self.projf[DKV, DH](ctx, self.xb, self.dw, self.wl(l, L_V), 0, self.v, m)
                ctx.enqueue_function[rms_k](
                    tt(ctx, self.k, 0, kh_l), tens_f32(ctx, self.dw, self.wl(l, L_KN), DHD, hd_l), tt(ctx, self.k, 0, kh_l),
                    Int32(DHD), EPS, grid_dim=m * DNKVH, block_dim=EW_THREADS,
                )
                for r in range(m):
                    ctx.enqueue_function[rope_k1](
                        tt(ctx, self.k, r * DKV, k1_l), Int32(pos[c0 + r]), Int32(DNKVH), FREQ, ptr(self.q),
                        grid_dim=(DNKVH, 1), block_dim=DHD // 2,
                    )
                ctx.enqueue_function[put_d](
                    ptr(self.k), ptr(self.v), ptr(self.kr, l * RING * DKV), ptr(self.vr, l * RING * DKV),
                    ptr(self.cells), grid_dim=m, block_dim=256,
                )
        self.upload_kpos(ctx)
        ctx.synchronize()
        if self.prof:
            self.pt[5] += Int(perf_counter_ns()) - ti

    def norm2(self, ctx: DeviceContext, src: DeviceBuffer[f32], g_off: Int, m: Int) raises:
        """x0 = rmsnorm(src, g) in f32 (the conv input) and xb = the same in bf16 (the conv-proj GEMM input)."""
        var G = tens_f32(ctx, self.dw, g_off, DH, h_l)
        ctx.enqueue_function[rms_x](
            tt(ctx, src, 0, x_l), G, tt(ctx, self.x0, 0, x_l), Int32(DH), EPS, grid_dim=m, block_dim=EW_THREADS
        )
        ctx.enqueue_function[rms_x](
            tt(ctx, src, 0, x_l), G, tt(ctx, self.xb, 0, x_l), Int32(DH), EPS, grid_dim=m, block_dim=EW_THREADS
        )

    def conv[ODT: DType, ACC: Bool](
        self, ctx: DeviceContext, x: DeviceBuffer[f32], base_off: Int, dst: DeviceBuffer[ODT], side: Int
    ) raises:
        ctx.enqueue_function[amar_df_conv[DH, DGS, ODT, ACC]](
            ptr(x), ptr(self.dyn), wptr[f32](self.dw, base_off), ptr(dst), Int32(NB), Int32(side),
            grid_dim=ceildiv(NB * DH, 256), block_dim=256,
        )

    def draft(mut self, ctx: DeviceContext, anchor: Int, pos0: Int) raises:
        """One block [anchor, MASK x 7] at pos0 .. pos0 + NB - 1; the lattice lands in lat_h [NB, COLS], row 0 zero.
        The block's own K/V go to the ring first (llama's build_attn stores them before attending)."""
        ctx.synchronize()
        self.t0 = Int(perf_counter_ns())
        self.pt[6] += 1
        for r in range(NB):
            self.toks_h[r] = Int32(anchor) if r == 0 else Int32(MASK)
            self.cells_h[r] = Int32((pos0 + r) % RING)
            self.put_kpos(pos0 + r)
        ctx.enqueue_copy(dst_buf=self.toks, src_buf=self.toks_h)
        ctx.enqueue_copy(dst_buf=self.cells, src_buf=self.cells_h)
        self.upload_kpos(ctx)
        var gguf_path = getenv("Q4X_GGUF_PATH", "")
        if self.emb_kind == 0 and gguf_path != "":
            var emb_data_off = Int(getenv("Q4X_EMB_GGUF_OFF", "0"))
            var row_bytes = (DH // 32) * 34
            var hh = ctx.enqueue_create_host_buffer[f32](NB * DH)
            for r in range(NB):
                var tok = Int(self.toks_h[r])
                with open(gguf_path, "r") as f:
                    _ = f.seek(Int(emb_data_off + tok * row_bytes))
                    var raw = f.read_bytes(row_bytes)
                    for blk in range(DH // 32):
                        var bp = blk * 34
                        var lo = Int(raw[bp])
                        var hi = Int(raw[bp + 1])
                        var bits = UInt16(lo | (hi << 8))
                        var sc = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](bits))[0].cast[DType.float32]()
                        for j in range(32):
                            var qv = Int(Int8(bitcast[DType.int8, 1](SIMD[DType.uint8, 1](raw[bp + 2 + j]))))
                            hh[r * DH + blk * 32 + j] = sc * Float32(qv)
            ctx.enqueue_copy(dst_buf=self.h, src_buf=hh)
            ctx.synchronize()
            if getenv("BARO_DF_DEBUG", "") == "1":
                print("df emb_cpu", hh[0], hh[1], hh[2], hh[DH-1])
        elif self.emb_kind == GT_Q4K or self.emb_kind == GT_Q6K:
            var emb_slices = (DH // 256) * 16
            if self.emb_kind == GT_Q4K:
                ctx.enqueue_function[mg_embed_kq_batch[GT_Q4K]](
                    self.tw.unsafe_ptr().unsafe_offset(self.emb_off), ptr(self.toks), Int32(0), ptr(self.h), Int32(DH),
                    grid_dim=(ceildiv(emb_slices, MG_NT), NB), block_dim=MG_NT,
                )
            else:
                ctx.enqueue_function[mg_embed_kq_batch[GT_Q6K]](
                    self.tw.unsafe_ptr().unsafe_offset(self.emb_off), ptr(self.toks), Int32(0), ptr(self.h), Int32(DH),
                    grid_dim=(ceildiv(emb_slices, MG_NT), NB), block_dim=MG_NT,
                )
        elif self.emb_kind == 0:
            ctx.enqueue_function[amar_embed_lookup_pos_q8[type_of(x_l), type_of(tok_l)]](
                self.tw.unsafe_ptr(), Int64(self.emb_off), tt(ctx, self.h, 0, x_l), tt(ctx, self.toks, 0, tok_l), Int32(0), Int32(DH),
                grid_dim=(ceildiv(DH, 256), NB), block_dim=256,
            )
        else:
            ctx.enqueue_function[embed_d](
                tens_bf16(ctx, self.tw, self.emb_off, VOCAB * DH, emb_l), tt(ctx, self.h, 0, x_l),
                tt(ctx, self.toks, 0, tok_l), Int32(0), Int32(DH), grid_dim=(ceildiv(DH, 256), NB), block_dim=256,
            )
        var scale = Float32(1.0) / sqrt(Float32(DHD))
        if getenv("BARO_DF_TRACE2", "0") == "1":
            var kh0 = ctx.enqueue_create_host_buffer[f32](8)
            ctx.enqueue_copy(dst_buf=kh0, src_buf=self.kr.create_sub_buffer[f32](0, 8))
            ctx.enqueue_copy(dst_buf=kh0.create_sub_buffer[f32](4, 4), src_buf=self.kr.create_sub_buffer[f32](5 * DKV, 4))
            ctx.synchronize()
            print("dfinjK L0 pos0h0", Float64(kh0[0]), Float64(kh0[1]), Float64(kh0[2]), Float64(kh0[3]), "pos5h0", Float64(kh0[4]), Float64(kh0[5]), Float64(kh0[6]), Float64(kh0[7]))
            var vh0 = ctx.enqueue_create_host_buffer[f32](8)
            ctx.enqueue_copy(dst_buf=vh0, src_buf=self.vr.create_sub_buffer[f32](0, 8))
            ctx.enqueue_copy(dst_buf=vh0.create_sub_buffer[f32](4, 4), src_buf=self.vr.create_sub_buffer[f32](5 * DKV, 4))
            ctx.synchronize()
            print("dfinjV L0 pos0h0", Float64(vh0[0]), Float64(vh0[1]), Float64(vh0[2]), Float64(vh0[3]), "pos5h0", Float64(vh0[4]), Float64(vh0[5]), Float64(vh0[6]), Float64(vh0[7]))
            var kh2 = ctx.enqueue_create_host_buffer[f32](16 * 4)
            for r in range(16):
                ctx.enqueue_copy(dst_buf=kh2.create_sub_buffer[f32](r * 4, 4), src_buf=self.kr.create_sub_buffer[f32]((32 + r) * DKV, 4))
            ctx.synchronize()
            for r in range(16):
                print("dfinjK32 r", r, Float64(kh2[r * 4]), Float64(kh2[r * 4 + 1]), Float64(kh2[r * 4 + 2]), Float64(kh2[r * 4 + 3]))
        self.tick(ctx, 0)
        for l in range(DNL):
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var eh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=eh, src_buf=self.h.create_sub_buffer[f32](0, DH))
                ctx.synchronize()
                var mxeh=Float32(0); var badeh=0
                for i in range(DH):
                    var ev=eh[i]
                    if ev!=ev: badeh+=1
                    elif ev>mxeh or -ev>mxeh: mxeh = ev if ev>0 else -ev
                print("df L0 h_in_max", mxeh, "h_in_nan", badeh)
            self.norm2(ctx, self.h, self.wl(l, L_ANORM), NB)
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var nh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=nh, src_buf=self.h.create_sub_buffer[f32](0, DH))
                var x0h = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=x0h, src_buf=self.x0.create_sub_buffer[f32](0, DH))
                var xbh = ctx.enqueue_create_host_buffer[bf16](DH)
                ctx.enqueue_copy(dst_buf=xbh, src_buf=self.xb.create_sub_buffer[bf16](0, DH))
                ctx.synchronize()
                var bad0=0; var badb=0; var mxx0=Float32(0)
                for i in range(DH):
                    var xv = x0h[i]
                    if xv!=xv: bad0+=1
                    elif xv>mxx0 or -xv>mxx0: mxx0 = xv if xv>0 else -xv
                    if xbh[i].cast[DType.float32]()!=xbh[i].cast[DType.float32](): badb+=1
                print("df norm0", nh[0], nh[1], nh[DH-1], "x0_max", mxx0, "x0_nan", bad0, "xb_nan", badb)
            self.projf[DDYN, DH](ctx, self.xb, self.dw, self.wl(l, L_ACP), 0, self.dyn, NB)
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var dynh = ctx.enqueue_create_host_buffer[f32](DDYN)
                ctx.enqueue_copy(dst_buf=dynh, src_buf=self.dyn.create_sub_buffer[f32](0, DDYN))
                ctx.synchronize()
                var mxdyn=Float32(0)
                for i in range(DDYN):
                    var dv = dynh[i]
                    if dv==dv and (dv>mxdyn or -dv>mxdyn): mxdyn = dv if dv>0 else -dv
                print("df L0 dyn_max", mxdyn)
            self.conv[f32, False](ctx, self.x0, self.wl(l, L_ACB), self.xb, 0)
            if getenv("BARO_DF_TRACE2", "0") == "1" and l == 0:
                var xh1 = ctx.enqueue_create_host_buffer[f32](4)
                ctx.enqueue_copy(dst_buf=xh1, src_buf=self.xb.create_sub_buffer[f32](DH, 4))
                ctx.synchronize()
                print("dfL0 xb row1[:4]", Float64(xh1[0]), Float64(xh1[1]), Float64(xh1[2]), Float64(xh1[3]))
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var xh = ctx.enqueue_create_host_buffer[bf16](DH)
                ctx.enqueue_copy(dst_buf=xh, src_buf=self.xb.create_sub_buffer[bf16](0, DH))
                ctx.synchronize()
                var bad=0
                for i in range(DH):
                    var v = xh[i].cast[DType.float32]()
                    if v!=v: bad+=1
                print("df L0 xb_after_conv_nan", bad, "of", DH, "v0", xh[0].cast[DType.float32]())
            self.projf[DQ, DH](ctx, self.xb, self.dw, self.wl(l, L_Q), 0, self.q, NB)
            self.projf[DKV, DH](ctx, self.xb, self.dw, self.wl(l, L_K), 0, self.k, NB)
            self.projf[DKV, DH](ctx, self.xb, self.dw, self.wl(l, L_V), 0, self.v, NB)
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var qh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=qh, src_buf=self.q.create_sub_buffer[f32](0, DH))
                var kh = ctx.enqueue_create_host_buffer[f32](DKV)
                ctx.enqueue_copy(dst_buf=kh, src_buf=self.k.create_sub_buffer[f32](0, DKV))
                var vh = ctx.enqueue_create_host_buffer[f32](DKV)
                ctx.enqueue_copy(dst_buf=vh, src_buf=self.v.create_sub_buffer[f32](0, DKV))
                var dhb = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=dhb, src_buf=self.dyn.create_sub_buffer[f32](0, DH))
                ctx.synchronize()
                var badq=0; var badk=0; var badd=0; var badv=0
                var mxv=Float32(0); var mxk=Float32(0)
                for i in range(DH):
                    if qh[i] != qh[i]:
                        badq += 1
                    if dhb[i] != dhb[i]:
                        badd += 1
                for i in range(DKV):
                    if kh[i] != kh[i]:
                        badk += 1
                    else:
                        var av = kh[i]
                        if av < 0:
                            av = -av
                        if av > mxk:
                            mxk = av
                    if vh[i] != vh[i]:
                        badv += 1
                    else:
                        var av2 = vh[i]
                        if av2 < 0:
                            av2 = -av2
                        if av2 > mxv:
                            mxv = av2
                print("df L0 proj q_nan", badq, "k_nan", badk, "v_nan", badv, "dyn_nan", badd, "q0", qh[0], "kmax", mxk, "vmax", mxv)
            ctx.enqueue_function[rms_q](
                tt(ctx, self.q, 0, qh_l), tens_f32(ctx, self.dw, self.wl(l, L_QN), DHD, hd_l), tt(ctx, self.q, 0, qh_l),
                Int32(DHD), EPS, grid_dim=NB * DNQH, block_dim=EW_THREADS,
            )
            ctx.enqueue_function[rms_k](
                tt(ctx, self.k, 0, kh_l), tens_f32(ctx, self.dw, self.wl(l, L_KN), DHD, hd_l), tt(ctx, self.k, 0, kh_l),
                Int32(DHD), EPS, grid_dim=NB * DNKVH, block_dim=EW_THREADS,
            )
            ctx.enqueue_function[rope_q](
                tt(ctx, self.q, 0, qh_l), Int32(pos0), Int32(DNQH), FREQ, ptr(self.q),
                grid_dim=(DNQH, NB), block_dim=DHD // 2,
            )
            ctx.enqueue_function[rope_k](
                tt(ctx, self.k, 0, kh_l), Int32(pos0), Int32(DNKVH), FREQ, ptr(self.q),
                grid_dim=(DNKVH, NB), block_dim=DHD // 2,
            )
            if getenv("BARO_DF_TRACE2", "0") == "1" and l == 0:
                var qh1 = ctx.enqueue_create_host_buffer[f32](8)
                ctx.enqueue_copy(dst_buf=qh1.create_sub_buffer[f32](0, 4), src_buf=self.q.create_sub_buffer[f32](DQ, 4))
                ctx.enqueue_copy(dst_buf=qh1.create_sub_buffer[f32](4, 4), src_buf=self.k.create_sub_buffer[f32](DKV, 4))
                ctx.synchronize()
                print("dfL0 Q row1h0[:4]", Float64(qh1[0]), Float64(qh1[1]), Float64(qh1[2]), Float64(qh1[3]), "K", Float64(qh1[4]), Float64(qh1[5]), Float64(qh1[6]), Float64(qh1[7]))
                var vh1 = ctx.enqueue_create_host_buffer[f32](4)
                ctx.enqueue_copy(dst_buf=vh1, src_buf=self.v.create_sub_buffer[f32](DKV, 4))
                ctx.synchronize()
                print("dfL0 V row1h0[:4]", Float64(vh1[0]), Float64(vh1[1]), Float64(vh1[2]), Float64(vh1[3]))
            ctx.enqueue_function[put_d](
                ptr(self.k), ptr(self.v), ptr(self.kr, l * RING * DKV), ptr(self.vr, l * RING * DKV),
                ptr(self.cells), grid_dim=NB, block_dim=256,
            )
            ctx.enqueue_function[attn_d](
                ptr(self.q), ptr(self.kr, l * RING * DKV), ptr(self.vr, l * RING * DKV), ptr(self.kpos_d),
                ptr(self.ao), Int32(pos0), Int32(NB), scale, grid_dim=(DNQH, NB), block_dim=DHD,
            )
            if getenv("BARO_DF_TRACE2", "0") == "1" and l == 0:
                var ah1 = ctx.enqueue_create_host_buffer[bf16](4)
                ctx.enqueue_copy(dst_buf=ah1, src_buf=self.ao.create_sub_buffer[bf16](DQ, 4))
                ctx.synchronize()
                print("dfL0 ao row1h0[:4]", Float64(ah1[0].cast[f32]()), Float64(ah1[1].cast[f32]()), Float64(ah1[2].cast[f32]()), Float64(ah1[3].cast[f32]()))
                var rh1 = ctx.enqueue_create_host_buffer[f32](8)
                ctx.enqueue_copy(dst_buf=rh1.create_sub_buffer[f32](0, 4), src_buf=self.kr.create_sub_buffer[f32](69 * DKV, 4))
                ctx.enqueue_copy(dst_buf=rh1.create_sub_buffer[f32](4, 4), src_buf=self.vr.create_sub_buffer[f32](69 * DKV, 4))
                ctx.synchronize()
                print("dfL0 ring69 K", Float64(rh1[0]), Float64(rh1[1]), Float64(rh1[2]), Float64(rh1[3]), "V", Float64(rh1[4]), Float64(rh1[5]), Float64(rh1[6]), Float64(rh1[7]))
            self.proj[DH, DQ](ctx, self.ao, self.dw, self.wl(l, L_O), 0, self.o, NB)
            if getenv("BARO_DF_TRACE2", "0") == "1" and l == 0:
                var oh1 = ctx.enqueue_create_host_buffer[f32](4)
                ctx.enqueue_copy(dst_buf=oh1, src_buf=self.o.create_sub_buffer[f32](DH, 4))
                ctx.synchronize()
                print("dfL0 o row1[:4]", Float64(oh1[0]), Float64(oh1[1]), Float64(oh1[2]), Float64(oh1[3]))
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var aoh = ctx.enqueue_create_host_buffer[bf16](DQ)
                ctx.enqueue_copy(dst_buf=aoh, src_buf=self.ao.create_sub_buffer[bf16](0, DQ))
                var oh2 = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=oh2, src_buf=self.o.create_sub_buffer[f32](0, DH))
                var qh2 = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=qh2, src_buf=self.q.create_sub_buffer[f32](0, DH))
                ctx.synchronize()
                var bado=0; var bada=0; var mxo=Float32(0); var mxa=Float32(0); var mxq=Float32(0)
                for i in range(DH):
                    var v=oh2[i]
                    if v!=v: bado+=1
                    elif v>mxo or -v>mxo: mxo = v if v>0 else -v
                    var qv=qh2[i]
                    if qv==qv and (qv>mxq or -qv>mxq): mxq = qv if qv>0 else -qv
                for i in range(DQ):
                    var v=aoh[i].cast[DType.float32]()
                    if v!=v: bada+=1
                    elif v>mxa or -v>mxa: mxa = v if v>0 else -v
                print("df L0 attn ao_max", mxa, "ao_nan", bada, "o_max", mxo, "o_nan", bado, "q_max_after_norm", mxq)
            self.conv[f32, True](ctx, self.o, self.wl(l, L_ACB), self.h, 1)
            self.tick(ctx, 1)
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var hh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=hh, src_buf=self.h.create_sub_buffer[f32](0, DH))
                var oh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=oh, src_buf=self.o.create_sub_buffer[f32](0, DH))
                var qh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=qh, src_buf=self.q.create_sub_buffer[f32](0, DH))
                ctx.synchronize()
                var badh=0; var bado2=0; var badq=0
                for i in range(DH):
                    if hh[i]!=hh[i]: badh+=1
                    if oh[i]!=oh[i]: bado2+=1
                    if qh[i]!=qh[i]: badq+=1
                print("df L0 after_attn h_nan", badh, "o_nan", bado2, "q_nan", badq, "h0", hh[0])
            self.norm2(ctx, self.h, self.wl(l, L_FNORM), NB)
            self.projf[DDYN, DH](ctx, self.xb, self.dw, self.wl(l, L_FCP), 0, self.dyn, NB)
            self.conv[f32, False](ctx, self.x0, self.wl(l, L_FCB), self.xb, 0)
            self.gemmf[DFFN, DH](ctx, self.xb, self.dw, self.wl(l, L_G), 0, self.p, NB)
            self.gemmf[DFFN, DH](ctx, self.xb, self.dw, self.wl(l, L_U), 0, self.p2, NB)
            ctx.enqueue_function[swiglu_b](
                tt(ctx, self.p, 0, pffn_l), tt(ctx, self.p2, 0, pffn_l), tt(ctx, self.fb, 0, ffn_l), Int32(NB),
                Int32(DFFN), grid_dim=ceildiv(NB * DFFN, 256), block_dim=256,
            )
            self.proj[DH, DFFN](ctx, self.fb, self.dw, self.wl(l, L_D), 0, self.o, NB)
            self.conv[f32, True](ctx, self.o, self.wl(l, L_FCB), self.h, 1)
            if getenv("BARO_DF_TRACE2", "0") == "1":
                var lh1 = ctx.enqueue_create_host_buffer[f32](4)
                ctx.enqueue_copy(dst_buf=lh1, src_buf=self.h.create_sub_buffer[f32](DH, 4))
                ctx.synchronize()
                print("dfL", l, "h1[:4]", Float64(lh1[0]), Float64(lh1[1]), Float64(lh1[2]), Float64(lh1[3]))
            self.tick(ctx, 2)
            if getenv("BARO_DF_DEBUG", "") == "1" and l == 0:
                var hh = ctx.enqueue_create_host_buffer[f32](DH)
                ctx.enqueue_copy(dst_buf=hh, src_buf=self.h.create_sub_buffer[f32](0, DH))
                ctx.synchronize()
                var bad = 0
                for i in range(DH):
                    if hh[i] != hh[i]: bad += 1
                print("df h_after_layer0_nan", bad, "of", DH, "v0", hh[0])
        if getenv("BARO_DF_DEBUG", "") == "1":
            var hh = ctx.enqueue_create_host_buffer[f32](DH)
            ctx.enqueue_copy(dst_buf=hh, src_buf=self.h.create_sub_buffer[f32](0, DH))
            ctx.synchronize()
            var bad = 0
            for i in range(DH):
                if hh[i] != hh[i]: bad += 1
            print("df h_pre_final_norm_nan", bad, "of", DH, "v0", hh[0])
        ctx.enqueue_function[rms_x](
            tt(ctx, self.h, 0, x_l), tens_f32(ctx, self.dw, self.out_norm, DH, h_l), tt(ctx, self.xb, 0, x_l),
            Int32(DH), EPS, grid_dim=NB, block_dim=EW_THREADS,
        )
        if getenv("BARO_DF_DEBUG", "") == "1":
            var xh = ctx.enqueue_create_host_buffer[f32](DH)
            ctx.enqueue_copy(dst_buf=xh, src_buf=self.xb.create_sub_buffer[f32](0, DH))
            ctx.synchronize()
            var bad = 0
            for i in range(DH):
                if xh[i] != xh[i]: bad += 1
            print("df xb_post_final_norm_nan", bad, "of", DH, "v0", xh[0])
        ctx.enqueue_function[mg_f32_to_bf16](ptr(self.xb), ptr(self.featb), Int32(NB * DH), grid_dim=ceildiv(NB * DH, MG_NT * 8), block_dim=MG_NT)
        if (self.head_kind == GT_Q4K or self.head_kind == GT_Q6K) and getenv("BARO_DF_HEAD_PROJ", "0") != "1":
            comptime k_head_q4 = amar_matmul_prefill_kq_coal[GT_Q4K, 1, 4, 1, 1, False, type_of(x_l), type_of(v_l), WAVES=4]
            comptime k_head_q6 = amar_matmul_prefill_kq_coal[GT_Q6K, 1, 4, 1, 1, False, type_of(x_l), type_of(v_l), WAVES=4]
            if self.head_kind == GT_Q4K:
                ctx.enqueue_function[k_head_q4](
                    tt(ctx, self.featb, 0, x_l), self.tw.unsafe_ptr().unsafe_offset(self.head_off), tt(ctx, self.logits, 0, v_l),
                    Int32(NB), Int32(VOCAB), Int32(DH), grid_dim=(ceildiv(VOCAB, 64), ceildiv(NB, 16)), block_dim=128,
                )
            else:
                ctx.enqueue_function[k_head_q6](
                    tt(ctx, self.featb, 0, x_l), self.tw.unsafe_ptr().unsafe_offset(self.head_off), tt(ctx, self.logits, 0, v_l),
                    Int32(NB), Int32(VOCAB), Int32(DH), grid_dim=(ceildiv(VOCAB, 64), ceildiv(NB, 16)), block_dim=128,
                )
        else:
            ctx.enqueue_function[mg_f32_to_bf16](ptr(self.xb), ptr(self.featb), Int32(NB * DH), grid_dim=ceildiv(NB * DH, MG_NT * 8), block_dim=MG_NT)
            self.proj[VOCAB, DH](ctx, self.featb, self.tw, self.head_off, self.head_kind, self.logits, NB)
        comptime if SOFTCAP > 0:
            ctx.enqueue_function[mg_scale_softcap](
                ptr(self.logits), Int32(NB * VOCAB), LOGIT_SCALE, SOFTCAP,
                grid_dim=ceildiv(NB * VOCAB, MG_NT), block_dim=MG_NT,
            )
        self.tick(ctx, 3)
        if getenv("BARO_DF_DEBUG", "") == "1":
            var lh = ctx.enqueue_create_host_buffer[f32](VOCAB)
            ctx.enqueue_copy(dst_buf=lh, src_buf=self.logits.create_sub_buffer[f32](0, VOCAB))
            ctx.synchronize()
            var nbad = 0
            var bi = 0
            var bv = lh[0]
            for i in range(VOCAB):
                var v = lh[i]
                if v != v:
                    nbad += 1
                if v > bv:
                    bv = lh[i]
                    bi = i
            print("df logits_nan", nbad, "of", VOCAB, "top0", bi, "val", bv)
        self.projf[RANK, DH](ctx, self.xb, self.dw, self.sel_h, 0, self.gate, NB)
        ctx.enqueue_function[topk_d](
            ptr(self.logits), ptr(self.cand), ptr(self.unary), Int32(VOCAB), grid_dim=NB - 1, block_dim=256
        )
        comptime NSEL = VOCAB * RANK
        ctx.enqueue_function[lat_d](
            ptr(self.cand), ptr(self.unary), ptr(self.gate), wptr[DType.int8](self.dw, self.sel_s),
            wptr[DType.float16](self.dw, self.sel_s + NSEL), wptr[DType.int8](self.dw, self.sel_p),
            wptr[DType.float16](self.dw, self.sel_p + NSEL), Int32(anchor), ptr(self.lat), Int32(COLS),
            grid_dim=(NB - 1, TOPK), block_dim=TOPK,
        )
        ctx.enqueue_copy(dst_buf=self.lat_h, src_buf=self.lat)
        ctx.synchronize()
        if getenv("BARO_DF_TRACE2", "0") == "1":
            var uh = ctx.enqueue_create_host_buffer[f32](TOPK)
            ctx.enqueue_copy(dst_buf=uh, src_buf=self.unary.create_sub_buffer[f32](TOPK, TOPK))
            ctx.synchronize()
            var s4 = String("dfrow1 trueunary:")
            for j in range(TOPK):
                s4 += " " + String(Float64(uh[j]))
            print(s4)
            var gh = ctx.enqueue_create_host_buffer[f32](RANK)
            ctx.enqueue_copy(dst_buf=gh, src_buf=self.gate.create_sub_buffer[f32](RANK, RANK))
            ctx.synchronize()
            var gmax = Float32(0)
            var gsum = Float32(0)
            for j in range(RANK):
                var av = gh[j]
                if av < 0:
                    av = -av
                if av > gmax:
                    gmax = av
                gsum += av
            print("dfrow1 gate max", Float64(gmax), "meanabs", Float64(gsum / RANK), "g0..3", Float64(gh[0]), Float64(gh[1]), Float64(gh[2]), Float64(gh[3]))
            var sa = String("dfrow1 gateall:")
            for j in range(RANK):
                sa += " " + String(Float64(gh[j]))
            print(sa)
        self.tick(ctx, 4)

    def start(self, ctx: DeviceContext) raises -> Int:
        if self.prof:
            ctx.synchronize()
        return Int(perf_counter_ns())

    def tick(mut self, ctx: DeviceContext, i: Int) raises:
        if self.prof:
            ctx.synchronize()
            var now = Int(perf_counter_ns())
            self.pt[i] += now - self.t0
            self.t0 = now

    def prof_line(mut self) -> String:
        """Mean ms per draft of each stage since the last call; resets the counters."""
        var names: List[String] = ["embed", "attn", "ffn", "head", "select", "inject"]
        var s = String("dflash2 prof ms/draft (") + String(self.pt[6]) + " drafts):"
        for i in range(6):
            s += " " + names[i] + " " + String(Float64(self.pt[i]) / 1e6 / Float64(max(self.pt[6], 1)))
        for i in range(7):
            self.pt[i] = 0
        return s

    def walk(self) -> List[Int]:
        """Greedy walk of lat_h (speculative.cpp:1419-1466, p_min 0): the NB - 1 draft ids."""
        if getenv("BARO_DF_TRACE2", "0") == "1":
            var s = String("dfrow1 cand:")
            for j in range(TOPK):
                s += " " + String(Int(self.lat_h[COLS + j]))
            print(s)
            var s3 = String("dfrow1 score0:")
            for j in range(TOPK):
                s3 += " " + String(Float64(self.lat_h[COLS + TOPK + j]))
            print(s3)
        var ids = List[Int]()
        var pred = 0
        for i in range(1, NB):
            var row = i * COLS + TOPK + pred * TOPK
            var best = 0
            for j in range(1, TOPK):
                if self.lat_h[row + j] > self.lat_h[row + best]:
                    best = j
            pred = best
            ids.append(Int(self.lat_h[i * COLS + pred]))
        return ids^

    def reset(mut self):
        for i in range(RING):
            self.kpos[i] = -1
