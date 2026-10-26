# M4: Llama greedy decode. Prompt tokens 0..T-2 in one batched forward (unless "noprefill"), then one token per step;
# KV cache paged as mojo-baro's attention expects, argmax on the host.
# usage: decode MODEL.gguf IDS_CSV N [noprefill]   -> prints the N generated ids, comma separated (build -D WMMA_TB=1 -D WMMA_C_F16=0)
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from attn import KVT, KVPAGE, KVHSTR
from weights import Weights
from llama import Pass, forward, norm, linear
from model import H, VOCAB, NKVH, N_LAYERS

comptime TMAX = 512
comptime PAGES = TMAX // KVPAGE

def main() raises:
    var args = argv()
    var ctx = DeviceContext()
    var w = Weights(ctx, String(args[1]))
    var prompt = List[Int]()
    for s in String(args[2]).split(","):
        prompt.append(Int(s))
    var n_gen = Int(args[3])
    var eps = Float32(w.idx.gguf.akv_float("attention.layer_norm_rms_epsilon", 1e-5))
    if len(prompt) + n_gen > TMAX:
        raise Error("decode: context over " + String(TMAX))

    comptime NKVE = PAGES * N_LAYERS * NKVH * KVHSTR
    var kc = ctx.enqueue_create_buffer[KVT](NKVE)
    var vc = ctx.enqueue_create_buffer[KVT](NKVE)
    var Kc = TileTensor(kc, row_major[NKVE]())
    var Vc = TileTensor(vc, row_major[NKVE]())
    var tab_h = ctx.enqueue_create_host_buffer[DType.int32](PAGES)
    var tok_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX) # one id slot per position: no host buffer is rewritten in flight
    var lh = ctx.enqueue_create_host_buffer[DType.float32](VOCAB)
    ctx.synchronize()
    for i in range(PAGES):
        tab_h[i] = Int32(i)
    for i in range(len(prompt)):
        tok_h[i] = Int32(prompt[i])
    var tab_d = ctx.enqueue_create_buffer[DType.int32](PAGES)
    var tok_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    ctx.enqueue_copy(dst_buf=tab_d, src_buf=tab_h)
    ctx.enqueue_copy(dst_buf=tok_d, src_buf=tok_h)
    var tab = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(tab_d.unsafe_ptr()))
    var toks = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(tok_d.unsafe_ptr()))
    var one = Pass[1](ctx)

    var t0 = perf_counter_ns()
    var start = 0
    var head = len(prompt) - 1
    if head > 0 and not (len(args) > 4 and String(args[4]) == "noprefill"):
        if head <= 128:
            forward(ctx, w, Pass[128](ctx), toks, 0, head, Kc, Vc, tab, eps)
        else:
            forward(ctx, w, Pass[TMAX](ctx), toks, 0, head, Kc, Vc, tab, eps)
        ctx.synchronize()
        start = head
    var prefill_ms = Float64(perf_counter_ns() - t0) / 1e6
    var out = List[Int]()
    var t_first = 0
    for pos in range(start, len(prompt) + n_gen - 1):
        forward(ctx, w, one, toks + pos, pos, 1, Kc, Vc, tab, eps)
        if pos + 1 < len(prompt):
            continue
        norm(ctx, w, one, "output_norm.weight", 1, eps)
        linear[0, VOCAB, H](ctx, w, one, "token_embd.weight", 1, "xn", "logits", "logits")
        ctx.enqueue_copy(dst_buf=lh, src_buf=one.arena.create_sub_buffer[DType.float32]((one.o["logits"] - Int(one.arena.unsafe_ptr())) // 4, VOCAB))
        ctx.synchronize()
        if t_first == 0:
            t_first = Int(perf_counter_ns() - t0)
        var best = 0
        for i in range(VOCAB):
            if lh[i] > lh[best]:
                best = i
        out.append(best)
        tok_h[pos + 1] = Int32(best)
        ctx.enqueue_copy(dst_buf=tok_d.create_sub_buffer[DType.int32](pos + 1, 1), src_buf=tok_h.create_sub_buffer[DType.int32](pos + 1, 1))
    var s = String()
    for i in range(len(out)):
        s += (String(",") if i else String()) + String(out[i])
    print(s)
    var dec_ms = Float64(Int(perf_counter_ns() - t0) - t_first) / 1e6
    print("prefill_ms", prefill_ms, "prompt_ms", Float64(t_first) / 1e6, "decode_tok_s", Float64(len(out) - 1) / dec_ms * 1e3)
