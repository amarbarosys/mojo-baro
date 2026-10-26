# M4: Llama greedy decode on mojo-baro's kernels. One token per step (prompt included), intermediates in one arena placed
# by plan(), KV cache paged as mojo-baro's attention expects, argmax on the host.
# usage: decode MODEL.gguf IDS_CSV N   -> prints the N generated ids, comma separated
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu import global_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, TensorLayout, row_major
from elementwise import amar_rmsnorm, EW_THREADS
from gemv_kq import amar_gemv_kq
from attn import amar_kv_append2, amar_attn_decode_gqa, KVT, KVPAGE, KVHSTR
from moe import q6k_value, Q6K_BYTES
from q4x_kernels import UP
from rope import wg_rope_norm
from weights import Weights
from plan import Buf, plan
from prefill import prefill
from model import H, FFN, VOCAB, HD, NQH, NKVH, N_LAYERS, QF, KV

comptime f32 = DType.float32
comptime TMAX = 512
comptime PAGES = TMAX // KVPAGE

def wg_embed_q6k[OL: TensorLayout](W: UP, O: TileTensor[f32, OL, MutAnyOrigin], token: Int32):
    var i = Int(global_idx.x)
    if i < H:
        O[0, i] = rebind[O.ElementType](q6k_value(W, Int(token) * (H // 256) * Q6K_BYTES, i))

def tt[L: TensorLayout](ctx: DeviceContext, addr: Int, l: L) -> TileTensor[f32, L, MutAnyOrigin]:
    var b = DeviceBuffer[f32](ctx, Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr), l.size(), owning=False)
    return rebind[TileTensor[f32, L, MutAnyOrigin]](TileTensor(b, l))

def gemv[EPI: Int, XL: TensorLayout, CL: TensorLayout, OL: TensorLayout](ctx: DeviceContext, w: Weights, name: String,
        X: TileTensor[f32, XL, MutAnyOrigin], C: TileTensor[f32, CL, MutAnyOrigin], O: TileTensor[f32, OL, MutAnyOrigin]) raises:
    var r = w.ref(name)
    var n = r.dims[1]
    var wp = UP(unsafe_from_address=w.addr(name))
    var g = (n + 7) // 8
    if r.gtype == 12:
        ctx.enqueue_function[amar_gemv_kq[12, 12, EPI, XL, CL, OL, f32]](X, wp, C, O, Int32(n), Int32(r.dims[0]), Int32(n), Int32(0), grid_dim=g, block_dim=256)
    elif r.gtype == 14:
        ctx.enqueue_function[amar_gemv_kq[14, 14, EPI, XL, CL, OL, f32]](X, wp, C, O, Int32(n), Int32(r.dims[0]), Int32(n), Int32(0), grid_dim=g, block_dim=256)
    else:
        raise Error("gemv: quant type " + String(r.gtype) + " for " + name)

def norm[XL: TensorLayout](ctx: DeviceContext, w: Weights, name: String, X: TileTensor[f32, XL, MutAnyOrigin],
        O: TileTensor[f32, XL, MutAnyOrigin], eps: Float32) raises:
    var G = tt(ctx, w.addr(name), row_major[H]())
    ctx.enqueue_function[amar_rmsnorm[XL, type_of(G).LayoutType, XL]](X, G, O, Int32(H), eps, grid_dim=1, block_dim=EW_THREADS)

def main() raises:
    var args = argv()
    var ctx = DeviceContext()
    var w = Weights(ctx, String(args[1]))
    var prompt = List[Int]()
    for s in String(args[2]).split(","):
        prompt.append(Int(s))
    var n_gen = Int(args[3])
    var eps = Float32(w.idx.gguf.akv_float("attention.layer_norm_rms_epsilon", 1e-5))

    comptime F = 4
    var b: List[Buf] = [
        Buf("x", H * F, 0, 9, 0), Buf("xn", H * F, 1, 9, 0), Buf("qkv", (QF + 2 * KV) * F, 2, 4, 0), Buf("att", QF * F, 4, 5, 0),
        Buf("g", FFN * F, 6, 7, 0), Buf("act", FFN * F, 7, 8, 0), Buf("logits", VOCAB * F, 8, 9, 0)]
    var arena = ctx.enqueue_create_buffer[f32](plan(b) // F)
    var a0 = Int(arena.unsafe_ptr())
    var X = tt(ctx, a0 + b[0].off, row_major[1, H]())
    var XN = tt(ctx, a0 + b[1].off, row_major[1, H]())
    var Q = tt(ctx, a0 + b[2].off, row_major[NQH, HD]())
    var Qv = tt(ctx, a0 + b[2].off, row_major[QF]())
    var K = tt(ctx, a0 + b[2].off + QF * F, row_major[NKVH, HD]())
    var Kv = tt(ctx, a0 + b[2].off + QF * F, row_major[KV]())
    var V = tt(ctx, a0 + b[2].off + (QF + KV) * F, row_major[NKVH, HD]())
    var Vv = tt(ctx, a0 + b[2].off + (QF + KV) * F, row_major[KV]())
    var ATT = tt(ctx, a0 + b[3].off, row_major[NQH, HD]())
    var ATTx = tt(ctx, a0 + b[3].off, row_major[1, QF]())
    var Gv = tt(ctx, a0 + b[4].off, row_major[FFN]())
    var ACT = tt(ctx, a0 + b[5].off, row_major[1, FFN]())
    var ACTv = tt(ctx, a0 + b[5].off, row_major[FFN]())
    var Xv = tt(ctx, a0 + b[0].off, row_major[H]())
    var LOG = tt(ctx, a0 + b[6].off, row_major[VOCAB]())
    var FF = tt(ctx, w.addr("rope_freqs.weight"), row_major[HD // 2]())

    comptime NKVE = PAGES * N_LAYERS * NKVH * KVHSTR
    comptime cache_l = row_major[NKVE]()
    var kc = ctx.enqueue_create_buffer[KVT](NKVE)
    var vc = ctx.enqueue_create_buffer[KVT](NKVE)
    var tab_h = ctx.enqueue_create_host_buffer[DType.int32](PAGES)
    var lh = ctx.enqueue_create_host_buffer[f32](VOCAB)
    ctx.synchronize()
    for p in range(PAGES):
        tab_h[p] = Int32(p)
    var tab = ctx.enqueue_create_buffer[DType.int32](PAGES)
    ctx.enqueue_copy(dst_buf=tab, src_buf=tab_h)
    var Kc = TileTensor(kc, cache_l)
    var Vc = TileTensor(vc, cache_l)
    var emb = UP(unsafe_from_address=w.addr("token_embd.weight"))

    var out = List[Int]()
    var t0 = perf_counter_ns()
    var start = 0
    if len(prompt) > 1 and not (len(args) > 4 and String(args[4]) == "noprefill"): # tokens 0..T-2 at once; decode runs the last
        var head = List[Int]()
        for i in range(len(prompt) - 1):
            head.append(prompt[i])
        var tp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(tab.unsafe_ptr()))
        if len(head) <= 128:
            prefill[128](ctx, w, head, Kc, Vc, tp, eps)
        elif len(head) <= TMAX:
            prefill[TMAX](ctx, w, head, Kc, Vc, tp, eps)
        start = len(head)
    var prefill_ms = Float64(perf_counter_ns() - t0) / 1e6
    var tok = prompt[start]
    var t_first = 0
    for pos in range(start, len(prompt) + n_gen - 1):
        if pos >= TMAX:
            raise Error("decode: context over " + String(TMAX))
        ctx.enqueue_function[wg_embed_q6k[type_of(X).LayoutType]](emb, X, Int32(tok), grid_dim=H // 256, block_dim=256)
        for l in range(N_LAYERS):
            var p = "blk." + String(l) + "."
            norm(ctx, w, p + "attn_norm.weight", X, XN, eps)
            gemv[0](ctx, w, p + "attn_q.weight", XN, Qv, Qv)
            gemv[0](ctx, w, p + "attn_k.weight", XN, Kv, Kv)
            gemv[0](ctx, w, p + "attn_v.weight", XN, Vv, Vv)
            ctx.enqueue_function[wg_rope_norm[type_of(Q).LayoutType, type_of(FF).LayoutType]](Q, FF, Int32(pos), Int32(NQH), grid_dim=(NQH, 1), block_dim=HD // 2)
            ctx.enqueue_function[wg_rope_norm[type_of(K).LayoutType, type_of(FF).LayoutType]](K, FF, Int32(pos), Int32(NKVH), grid_dim=(NKVH, 1), block_dim=HD // 2)
            ctx.enqueue_function[amar_kv_append2[type_of(cache_l), type_of(K).LayoutType, N_LAYERS]](
                Kc, Vc, K, V, tab.unsafe_ptr(), Int32(pos), Int32(l), grid_dim=(NKVH, 1, 2), block_dim=HD)
            ctx.enqueue_function[amar_attn_decode_gqa[type_of(Q).LayoutType, type_of(cache_l), type_of(Q).LayoutType, N_LAYERS]](
                Q, Kc, Vc, ATT, tab.unsafe_ptr(), Int32(pos + 1), Float32(0.125), Int32(l), grid_dim=(NKVH, 1), block_dim=HD)
            gemv[1](ctx, w, p + "attn_output.weight", ATTx, Xv, Xv)
            norm(ctx, w, p + "ffn_norm.weight", X, XN, eps)
            gemv[0](ctx, w, p + "ffn_gate.weight", XN, Gv, Gv)
            gemv[3](ctx, w, p + "ffn_up.weight", XN, Gv, ACTv)
            gemv[1](ctx, w, p + "ffn_down.weight", ACT, Xv, Xv)
        if pos + 1 < len(prompt):
            tok = prompt[pos + 1]
            continue
        norm(ctx, w, "output_norm.weight", X, XN, eps)
        gemv[0](ctx, w, "token_embd.weight", XN, LOG, LOG)
        ctx.enqueue_copy(dst_buf=lh, src_buf=arena.create_sub_buffer[f32](b[6].off // F, VOCAB))
        ctx.synchronize()
        if t_first == 0:
            t_first = Int(perf_counter_ns() - t0)
        var best = 0
        for i in range(VOCAB):
            if lh[i] > lh[best]:
                best = i
        tok = best
        out.append(tok)
    var s = String()
    for i in range(len(out)):
        s += (String(",") if i else String()) + String(out[i])
    print(s)
    var dec_ms = Float64(Int(perf_counter_ns() - t0) - t_first) / 1e6
    print("prefill_ms", prefill_ms, "prompt_ms", Float64(t_first) / 1e6, "decode_tok_s", Float64(len(out) - 1) / dec_ms * 1e3)
