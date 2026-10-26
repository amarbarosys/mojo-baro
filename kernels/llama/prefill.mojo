# Prefill: tokens 0..T-1 through all layers at once, filling the KV cache; decode then runs the last prompt token.
# Attention: mojo-baro's amar_attn_prefill assumes 256-wide heads (32 lanes x 8); the GQA decode kernel is causal over rows.
# GEMMs: each weight dequantised to an f16 scratch (exact q4_K/q6_K values), then the WMMA GEMM with B as stored [N,K]
# (build with -D WMMA_TB=1 -D WMMA_C_F16=0). Rows pad to the bucket TP (multiple of 128); pad rows are never read.
from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, TensorLayout, row_major
from bexp import exp
from attn import amar_kv_append2, amar_attn_decode_gqa, KVT
from gemv_kq import kq_lane16, kq_bytes
from std.math import fma
from q4x_kernels import UP
from matmul_wmma_pipe import amar_matmul_wmma_pipe
from rope import wg_rope_norm
from common import tv, norm, embed_rows
from weights import Weights
from plan import plan, from_steps
from model import H, FFN, HD, NQH, NKVH, N_LAYERS, QF, KV

comptime f32 = DType.float32
comptime f16 = DType.float16

def dequant[GT: Int](w: UP, o: Pointer[Float16, MutAnyOrigin], n32: Int32, k32: Int32):
    """16 values per thread with the decode GEMV's own unpack (kq_lane16), so prefill sees the same weights."""
    var t = Int(global_idx.x)
    var sbr = Int(k32) // 256
    if t < Int(n32) * sbr * 16:
        var sb = t // 16
        var r = kq_lane16[GT](w, sb * kq_bytes[GT](), t % 16)
        var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
        var at = (sb // sbr) * Int(k32) + (sb % sbr) * 256 + r[3]
        comptime for i in range(16):
            o[at + i] = v[i].cast[f16]()

def cast16(x: Pointer[Float32, MutAnyOrigin], o: Pointer[Float16, MutAnyOrigin], n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        o[i] = x[i].cast[f16]()

def swiglu16(g: Pointer[Float32, MutAnyOrigin], u: Pointer[Float32, MutAnyOrigin], o: Pointer[Float16, MutAnyOrigin], n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        o[i] = (g[i] / (1 + exp(-g[i])) * u[i]).cast[f16]()

def add(x: Pointer[Float32, MutAnyOrigin], t: Pointer[Float32, MutAnyOrigin], n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        x[i] += t[i]

def gemm[M: Int, N: Int, K: Int](ctx: DeviceContext, a: Int, b: Int, c: Int) raises:
    comptime B128 = ceildiv(N, 128) * ceildiv(M, 128)
    comptime WM = 4 if B128 >= 64 else 2
    comptime WN = 4 if 64 <= B128 < 512 else 2
    comptime TN = 4 if B128 >= 512 else 2
    var A = tv[f16](ctx, a, row_major[M, K]())
    var Bm = tv[f16](ctx, b, row_major[N, K]())
    var C = tv[f32](ctx, c, row_major[M, N]())
    ctx.enqueue_function[amar_matmul_wmma_pipe[type_of(A).LayoutType, type_of(Bm).LayoutType, type_of(C).LayoutType, WM, WN, 2, TN]](
        A, Bm, C, Int32(M), Int32(N), Int32(K), grid_dim=(ceildiv(N, WN * TN * 16), ceildiv(M, WM * 2 * 16)), block_dim=WM * WN * 32)

def wgemm[M: Int](ctx: DeviceContext, w: Weights, name: String, ws: Int, a: Int, c: Int) raises:
    """c[M,N] = a[M,K] @ W^T, W dequantised into the f16 scratch ws first."""
    var r = w.ref(name)
    var n = r.dims[1]
    var k = r.dims[0]
    var wp = UP(unsafe_from_address=w.addr(name))
    var o = Pointer[Float16, MutAnyOrigin](unsafe_from_address=ws)
    if r.gtype == 12:
        ctx.enqueue_function[dequant[12]](wp, o, Int32(n), Int32(k), grid_dim=ceildiv(n * k // 16, 256), block_dim=256)
    elif r.gtype == 14:
        ctx.enqueue_function[dequant[14]](wp, o, Int32(n), Int32(k), grid_dim=ceildiv(n * k // 16, 256), block_dim=256)
    else:
        raise Error("prefill: quant type " + String(r.gtype) + " for " + name)
    if n == H and k == H:
        gemm[M, H, H](ctx, a, ws, c)
    elif n == KV and k == H:
        gemm[M, KV, H](ctx, a, ws, c)
    elif n == FFN and k == H:
        gemm[M, FFN, H](ctx, a, ws, c)
    elif n == H and k == FFN:
        gemm[M, H, FFN](ctx, a, ws, c)
    else:
        raise Error("prefill: no GEMM shape " + String(n) + "x" + String(k))

def prefill[TP: Int, CL: TensorLayout](ctx: DeviceContext, w: Weights, toks: List[Int], Kc: TileTensor[KVT, CL, MutAnyOrigin],
        Vc: TileTensor[KVT, CL, MutAnyOrigin], tab: Pointer[Int32, MutAnyOrigin], eps: Float32) raises:
    var T = len(toks)
    comptime F = 4
    var steps: List[List[String]] = [["x"], ["x", "xn"], ["xn", "q", "ws"], ["xn", "k", "ws"], ["xn", "v", "ws"], ["q", "k", "v"],
        ["q", "att"], ["att", "a16"], ["a16", "tmp", "ws"], ["x", "tmp"], ["x", "xn"], ["xn", "g", "ws"], ["xn", "u", "ws"],
        ["g", "u", "a16"], ["a16", "tmp", "ws"], ["x", "tmp"]]
    var b = from_steps({"x": TP * H * F, "xn": TP * H * 2, "q": TP * QF * F, "k": TP * KV * F, "v": TP * KV * F, "att": TP * QF * F,
        "a16": TP * FFN * 2, "tmp": TP * H * F, "g": TP * FFN * F, "u": TP * FFN * F, "ws": FFN * H * 2}, steps)
    var arena = ctx.enqueue_create_buffer[DType.uint8](plan(b))
    var o = Dict[String, Int]()
    for x in b:
        o[x.name] = Int(arena.unsafe_ptr()) + x.off
    var th = ctx.enqueue_create_host_buffer[DType.int32](T)
    ctx.synchronize()
    for i in range(T):
        th[i] = Int32(toks[i])
    var td = ctx.enqueue_create_buffer[DType.int32](T)
    ctx.enqueue_copy(dst_buf=td, src_buf=th)
    var X = tv[f32](ctx, o["x"], row_major[TP, H]())
    var XN = tv[f16](ctx, o["xn"], row_major[TP, H]())
    var Q = tv[f32](ctx, o["q"], row_major[TP * NQH, HD]())
    var K = tv[f32](ctx, o["k"], row_major[TP * NKVH, HD]())
    var V = tv[f32](ctx, o["v"], row_major[TP * NKVH, HD]())
    var ATT = tv[f32](ctx, o["att"], row_major[TP * NQH, HD]())
    var FF = tv[f32](ctx, w.addr("rope_freqs.weight"), row_major[HD // 2]())
    def p32(n: String) raises {o} -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=o[n])
    def p16(n: String) raises {o} -> Pointer[Float16, MutAnyOrigin]:
        return Pointer[Float16, MutAnyOrigin](unsafe_from_address=o[n])

    ctx.enqueue_function[embed_rows](UP(unsafe_from_address=w.addr("token_embd.weight")), p32("x"), td.unsafe_ptr(), grid_dim=(H // 256, T), block_dim=256)
    for l in range(N_LAYERS):
        var p = "blk." + String(l) + "."
        norm(ctx, w, p + "attn_norm.weight", X, XN, eps, T)
        wgemm[TP](ctx, w, p + "attn_q.weight", o["ws"], o["xn"], o["q"])
        wgemm[TP](ctx, w, p + "attn_k.weight", o["ws"], o["xn"], o["k"])
        wgemm[TP](ctx, w, p + "attn_v.weight", o["ws"], o["xn"], o["v"])
        ctx.enqueue_function[wg_rope_norm[type_of(Q).LayoutType, type_of(FF).LayoutType]](Q, FF, Int32(0), Int32(NQH), grid_dim=(NQH, T), block_dim=HD // 2)
        ctx.enqueue_function[wg_rope_norm[type_of(K).LayoutType, type_of(FF).LayoutType]](K, FF, Int32(0), Int32(NKVH), grid_dim=(NKVH, T), block_dim=HD // 2)
        ctx.enqueue_function[amar_kv_append2[CL, type_of(K).LayoutType, N_LAYERS]](Kc, Vc, K, V, tab, Int32(0), Int32(l), grid_dim=(NKVH, T, 2), block_dim=HD)
        ctx.enqueue_function[amar_attn_decode_gqa[type_of(Q).LayoutType, CL, type_of(Q).LayoutType, N_LAYERS]]( # row r sees keys 0..r
            Q, Kc, Vc, ATT, tab, Int32(1), Float32(0.125), Int32(l), grid_dim=(NKVH, T), block_dim=HD)
        ctx.enqueue_function[cast16](p32("att"), p16("a16"), Int32(T * QF), grid_dim=ceildiv(T * QF, 256), block_dim=256)
        wgemm[TP](ctx, w, p + "attn_output.weight", o["ws"], o["a16"], o["tmp"])
        ctx.enqueue_function[add](p32("x"), p32("tmp"), Int32(T * H), grid_dim=ceildiv(T * H, 256), block_dim=256)
        norm(ctx, w, p + "ffn_norm.weight", X, XN, eps, T)
        wgemm[TP](ctx, w, p + "ffn_gate.weight", o["ws"], o["xn"], o["g"])
        wgemm[TP](ctx, w, p + "ffn_up.weight", o["ws"], o["xn"], o["u"])
        ctx.enqueue_function[swiglu16](p32("g"), p32("u"), p16("a16"), Int32(TP * FFN), grid_dim=ceildiv(TP * FFN, 256), block_dim=256)
        wgemm[TP](ctx, w, p + "ffn_down.weight", o["ws"], o["a16"], o["tmp"])
        ctx.enqueue_function[add](p32("x"), p32("tmp"), Int32(T * H), grid_dim=ceildiv(T * H, 256), block_dim=256)
    ctx.synchronize()
    _ = (arena^, td^)
