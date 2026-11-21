"""gguf_qwen3: a trained miniagi/latent checkpoint -> a qwen3 GGUF (F32) that llama.cpp and mojo-neuron load.

    gguf_qwen3 PARAMS.f32 TOK.json TOKCFG.json NAME OUT.gguf     (build with the model's -D LAT_* defines)

Weights: every layer matrix is stored [in, out] in params (the forward multiplies x W), ggml wants [out, in] rows: transposed.
Embedding [V, D] is row-per-token and tied (no output.weight). q_norm / k_norm are ones (the recipe has no QK-norm; qwen3
requires the tensors). Rope NEOX pairs (e, e + HD / 2), theta 10000, rms eps 1e-6, attention scale 1 / sqrt(HD).
Tokenizer: gpt2 BPE with bpeq's vocab and merges, pre-type qwen2 (superbpe when TOK.json carries bpeq's stage-2 split); specials control; chat template = TOKCFG's (Qwen3).
"""
from std.sys import argv
from std.memory import bitcast
from std.collections import Dict
from json import parse
from tokenizers import Tokenizer
from lmodel import D, H, L, FF, V, DD, DF, LAYER, GF, NP
from lops import QKN, SMAX

comptime HD = D // H
comptime T_U32 = 4
comptime T_F32 = 6
comptime T_BOOL = 7
comptime T_STR = 8
comptime T_ARR = 9
comptime T_I32 = 5


struct W:
    var b: List[UInt8]
    var nkv: Int

    def __init__(out self):
        self.b = List[UInt8]()
        self.nkv = 0

    def u32(mut self, v: Int):
        for k in range(4):
            self.b.append(UInt8((v >> (8 * k)) & 255))

    def u64(mut self, v: Int):
        for k in range(8):
            self.b.append(UInt8((v >> (8 * k)) & 255))

    def s(mut self, t: String):
        self.u64(t.byte_length())
        for x in t.as_bytes():
            self.b.append(x)

    def kv_str(mut self, k: String, v: String):
        self.s(k)
        self.u32(T_STR)
        self.s(v)
        self.nkv += 1

    def kv_u32(mut self, k: String, v: Int):
        self.s(k)
        self.u32(T_U32)
        self.u32(v)
        self.nkv += 1

    def kv_bool(mut self, k: String, v: Bool):
        self.s(k)
        self.u32(T_BOOL)
        self.b.append(UInt8(Int(v)))
        self.nkv += 1

    def kv_f32(mut self, k: String, v: Float32):
        self.s(k)
        self.u32(T_F32)
        var u = Int(UInt32(bitcast[DType.uint32](v)))
        self.u32(u)
        self.nkv += 1

    def kv_strs(mut self, k: String, v: List[String]):
        self.s(k)
        self.u32(T_ARR)
        self.u32(T_STR)
        self.u64(len(v))
        for x in v:
            self.s(x)
        self.nkv += 1

    def kv_i32s(mut self, k: String, v: List[Int]):
        self.s(k)
        self.u32(T_ARR)
        self.u32(T_I32)
        self.u64(len(v))
        for x in v:
            self.u32(x & 0xFFFFFFFF)
        self.nkv += 1


def tr(src: List[Float32], off: Int, rows: Int, cols: Int) -> List[Float32]:
    """[rows, cols] -> [cols, rows]."""
    var o = List[Float32](length=rows * cols, fill=0)
    for r in range(rows):
        for c in range(cols):
            o[c * rows + r] = src[off + r * cols + c]
    return o^


def seg(src: List[Float32], off: Int, n: Int) -> List[Float32]:
    var o = List[Float32](capacity=n)
    for i in range(n):
        o.append(src[off + i])
    return o^


def main() raises:
    comptime if not QKN:
        raise Error("FAIL build: qwen3 always RMS-normalises q and k per head; build and train with -D LAT_QKN=1")
    var a = argv()
    var raw = open(String(a[1]), "r").read_bytes()
    if len(raw) < NP * 4:
        raise Error("FAIL params: " + String(len(raw)) + " bytes, want >= " + String(NP * 4))
    var pf = raw.unsafe_ptr().unsafe_bitcast[Float32]()
    var p = List[Float32](capacity=NP)
    for i in range(NP):
        p.append(pf[i])
    var tk = Tokenizer(String(a[2]))
    var cfg = parse(open(String(a[3]), "r").read())
    var name = String(a[4])

    var names = List[String]()
    var dims = List[List[Int]]()
    var datas = List[List[Float32]]()

    def add(mut names: List[String], mut dims: List[List[Int]], mut datas: List[List[Float32]], n: String, d: List[Int], var x: List[Float32]):
        names.append(n)
        dims.append(d.copy())
        datas.append(x^)

    add(names, dims, datas, "token_embd.weight", [D, V], seg(p, 0, V * D))
    var ones = List[Float32](length=HD, fill=1)
    for l in range(L):
        var o = V * D + l * LAYER
        var bk = "blk." + String(l) + "."
        add(names, dims, datas, bk + "attn_norm.weight", [D], seg(p, o, D))
        add(names, dims, datas, bk + "attn_q.weight", [D, D], tr(p, o + D, D, D))
        add(names, dims, datas, bk + "attn_k.weight", [D, D], tr(p, o + D + DD, D, D))
        add(names, dims, datas, bk + "attn_v.weight", [D, D], tr(p, o + D + 2 * DD, D, D))
        add(names, dims, datas, bk + "attn_output.weight", [D, D], tr(p, o + D + 3 * DD, D, D))
        add(names, dims, datas, bk + "attn_q_norm.weight", [HD], ones.copy())
        add(names, dims, datas, bk + "attn_k_norm.weight", [HD], ones.copy())
        add(names, dims, datas, bk + "ffn_norm.weight", [D], seg(p, o + D + 4 * DD, D))
        add(names, dims, datas, bk + "ffn_gate.weight", [D, FF], tr(p, o + 2 * D + 4 * DD, D, FF))
        add(names, dims, datas, bk + "ffn_up.weight", [D, FF], tr(p, o + 2 * D + 4 * DD + DF, D, FF))
        add(names, dims, datas, bk + "ffn_down.weight", [FF, D], tr(p, o + 2 * D + 4 * DD + 2 * DF, FF, D))
    add(names, dims, datas, "output_norm.weight", [D], seg(p, GF, D))

    var w = W()
    w.kv_str("general.architecture", "qwen3")
    w.kv_str("general.name", name)
    w.kv_u32("general.alignment", 32)
    w.kv_u32("qwen3.block_count", L)
    w.kv_u32("qwen3.context_length", SMAX)
    w.kv_u32("qwen3.embedding_length", D)
    w.kv_u32("qwen3.feed_forward_length", FF)
    w.kv_u32("qwen3.attention.head_count", H)
    w.kv_u32("qwen3.attention.head_count_kv", H)
    w.kv_u32("qwen3.attention.key_length", HD)
    w.kv_u32("qwen3.attention.value_length", HD)
    w.kv_f32("qwen3.rope.freq_base", 10000)
    w.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
    w.kv_str("tokenizer.ggml.model", "gpt2")
    var xword = open(String(a[2]), "r").read().find("(?=(") >= 0  # bpeq stage 2 writes the superbpe digit-group split
    w.kv_str("tokenizer.ggml.pre", "superbpe" if xword else "qwen2")
    var toks = List[String]()
    var types = List[Int]()
    for i in range(len(tk.tokens)):
        toks.append(tk.tokens[i])
        types.append(3 if tk.added[i] else 1)
    w.kv_strs("tokenizer.ggml.tokens", toks)
    w.kv_i32s("tokenizer.ggml.token_type", types)
    var byr = Dict[Int, String]()
    var maxr = 0
    for e in tk.ranks.items():
        var rk = e.value >> 32
        byr[rk] = tk.tokens[e.key >> 32] + " " + tk.tokens[e.key & 0xFFFFFFFF]
        maxr = max(maxr, rk)
    var merges = List[String]()
    for rk in range(maxr + 1):
        if rk in byr:
            merges.append(byr[rk])
    w.kv_strs("tokenizer.ggml.merges", merges)
    w.kv_u32("tokenizer.ggml.eos_token_id", idof(tk, "<|im_end|>"))
    w.kv_u32("tokenizer.ggml.padding_token_id", idof(tk, "<|endoftext|>"))
    w.kv_u32("tokenizer.ggml.bos_token_id", idof(tk, "<|endoftext|>"))
    w.kv_bool("tokenizer.ggml.add_bos_token", False)
    var tmpl = open(String(a[6]), "r").read() if len(a) > 6 else cfg.get("chat_template").str()  # optional 6th arg: metis.jinja
    w.kv_str("tokenizer.chat_template", tmpl)

    var head = W()
    head.b.extend(String("GGUF").as_bytes())
    head.u32(3)
    head.u64(len(names))
    head.u64(w.nkv)
    head.b.extend(w.b.copy())
    var off = 0
    for i in range(len(names)):
        head.s(names[i])
        head.u32(len(dims[i]))
        for d in dims[i]:
            head.u64(d)
        head.u32(0)  # F32
        head.u64(off)
        off += ((len(datas[i]) * 4 + 31) // 32) * 32
    while len(head.b) % 32 != 0:
        head.b.append(0)
    var f = open(String(a[5]), "w")
    f.write_bytes(head.b)
    for i in range(len(names)):
        var db = List[UInt8](capacity=((len(datas[i]) * 4 + 31) // 32) * 32)
        for x in datas[i]:
            var u = Int(UInt32(bitcast[DType.uint32](x)))
            for k in range(4):
                db.append(UInt8((u >> (8 * k)) & 255))
        while len(db) % 32 != 0:
            db.append(0)
        f.write_bytes(db)
    f.close()
    print("gguf_qwen3:", len(names), "tensors,", w.nkv, "kv, vocab", len(toks), "merges", len(merges), "->", String(a[5]))


def idof(tk: Tokenizer, s: String) raises -> Int:
    for i in range(len(tk.tokens)):
        if tk.tokens[i] == s:
            return i
    raise Error("FAIL token: " + s + " not in the vocabulary")
