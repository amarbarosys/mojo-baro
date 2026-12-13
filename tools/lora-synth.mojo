"""Seeded random LoRA adapter for tests: a BLOR01 pack (serve/lora.mojo) and, with --gguf, the same adapter as a llama.cpp GGUF LoRA.

Usage: lora-synth OUT.blor --h H --qdim Q --kvdim K --ffn F --layers N [--rank R] [--alpha A] [--seed S]
                          [--kinds q,k,v,o,up,down,gate] [--b-gain G] [--zero-b] [--gguf OUT.gguf --arch ARCH]
A is U(-1, 1) / sqrt(in), B is G * U(-1, 1) / sqrt(rank) (G default 0.05; --zero-b writes B = 0). alpha defaults to rank (scale 1).
Build: mojo build tools/lora-synth.mojo -o OUT
"""
from std.sys import argv
from std.math import sqrt
from std.memory import bitcast


def put16(mut b: List[UInt8], v: Int):
    b.append(UInt8(v & 255))
    b.append(UInt8((v >> 8) & 255))


def put32(mut b: List[UInt8], v: Int):
    put16(b, v & 65535)
    put16(b, (v >> 16) & 65535)


def put64(mut b: List[UInt8], v: Int):
    put32(b, v & 0xFFFFFFFF)
    put32(b, (v >> 32) & 0xFFFFFFFF)


def putf32(mut b: List[UInt8], v: Float32):
    put32(b, Int(bitcast[DType.uint32, 1](v)[0]))


def putstr(mut b: List[UInt8], s: String):
    put64(b, s.byte_length())
    for c in s.as_bytes():
        b.append(c)


def rnd(mut st: UInt64) -> Float64:
    st ^= st << 13
    st ^= st >> 7
    st ^= st << 17
    return Float64(Int(st >> 11)) / Float64(1 << 53) * 2.0 - 1.0


def kind_of(name: String) raises -> Int:
    var names: List[String] = ["q", "k", "v", "o", "up", "down", "gate"]
    for i in range(len(names)):
        if names[i] == name:
            return i
    raise Error("unknown kind " + name + " (q,k,v,o,up,down,gate)")


def gguf_name(layer: Int, kind: Int) -> String:
    var sfx: List[String] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_down", "ffn_gate"]
    return "blk." + String(layer) + "." + sfx[kind] + ".weight"


def main() raises:
    var a = argv()
    if len(a) < 2:
        raise Error("usage: lora-synth OUT.blor --h H --qdim Q --kvdim K --ffn F --layers N [options], see the file header")
    var out = String(a[1])
    var h = 0
    var qdim = 0
    var kvdim = 0
    var ffn = 0
    var layers = 0
    var rank = 16
    var alpha: Float32 = -1
    var seed = 1
    var gain = 0.05
    var zero_b = False
    var gguf = String("")
    var arch = String("llama")
    var kinds = String("q,k,v,o,up,down,gate")
    var i = 2
    while i < len(a):
        var k = String(a[i])
        if k == "--zero-b":
            zero_b = True
            i += 1
            continue
        if i + 1 >= len(a):
            raise Error("option " + k + " needs a value")
        var v = String(a[i + 1])
        if k == "--h":
            h = Int(v)
        elif k == "--qdim":
            qdim = Int(v)
        elif k == "--kvdim":
            kvdim = Int(v)
        elif k == "--ffn":
            ffn = Int(v)
        elif k == "--layers":
            layers = Int(v)
        elif k == "--rank":
            rank = Int(v)
        elif k == "--alpha":
            alpha = Float32(Float64(v))
        elif k == "--seed":
            seed = Int(v)
        elif k == "--b-gain":
            gain = Float64(v)
        elif k == "--kinds":
            kinds = v
        elif k == "--gguf":
            gguf = v
        elif k == "--arch":
            arch = v
        else:
            raise Error("unknown option " + k)
        i += 2
    if h < 1 or qdim < 1 or kvdim < 1 or ffn < 1 or layers < 1 or rank < 1 or rank > 64:
        raise Error("--h --qdim --kvdim --ffn --layers are required, rank 1..64")
    if alpha < 0:
        alpha = Float32(rank)
    var ks = List[Int]()
    for p in kinds.split(","):
        ks.append(kind_of(String(p)))
    var st = UInt64(seed) * 2654435761 + 88172645463325252
    var rec = List[UInt8]()
    var data = List[Float32]()
    var names = List[String]()
    var dims_in = List[Int]()
    var dims_out = List[Int]()
    var a_offs = List[Int]()
    var b_offs = List[Int]()
    var nt = 0
    for l in range(layers):
        for kd in ks:
            var n_in = h
            var n_out = qdim
            if kd == 1 or kd == 2:
                n_out = kvdim
            elif kd == 3:
                n_in = qdim
                n_out = h
            elif kd == 4 or kd == 6:
                n_out = ffn
            elif kd == 5:
                n_in = ffn
                n_out = h
            put16(rec, l)
            put16(rec, kd)
            put32(rec, n_in)
            put32(rec, n_out)
            put32(rec, len(data))
            a_offs.append(len(data))
            var inv = 1.0 / sqrt(Float64(n_in))
            for _ in range(rank * n_in):
                data.append(Float32(rnd(st) * inv))
            put32(rec, len(data))
            b_offs.append(len(data))
            var invr = gain / sqrt(Float64(rank))
            for _ in range(n_out * rank):
                data.append(Float32(0.0 if zero_b else rnd(st) * invr))
            names.append(gguf_name(l, kd))
            dims_in.append(n_in)
            dims_out.append(n_out)
            nt += 1
    var b = List[UInt8]()
    for c in String("BLOR01").as_bytes():
        b.append(c)
    b.append(0)
    b.append(0)
    put32(b, nt)
    put32(b, rank)
    putf32(b, alpha)
    for c in rec:
        b.append(c)
    for v in data:
        putf32(b, v)
    with open(out, "w") as f:
        f.write_bytes(Span(b))
    print("lora-synth: " + out + ": " + String(nt) + " targets, rank " + String(rank) + ", alpha " + String(alpha) + ", seed " + String(seed) + ", B " + (String("zero") if zero_b else String("gain ") + String(gain)) + ", " + String(len(b)) + " bytes")
    if gguf != "":
        var g = List[UInt8]()
        for c in String("GGUF").as_bytes():
            g.append(c)
        put32(g, 3)
        put64(g, 2 * nt)
        put64(g, 4)
        putstr(g, "general.architecture")
        put32(g, 8)
        putstr(g, arch)
        putstr(g, "general.type")
        put32(g, 8)
        putstr(g, "adapter")
        putstr(g, "adapter.type")
        put32(g, 8)
        putstr(g, "lora")
        putstr(g, "adapter.lora.alpha")
        put32(g, 6)
        putf32(g, alpha)
        var off = 0
        for t in range(nt):
            putstr(g, names[t] + ".lora_a")
            put32(g, 2)
            put64(g, dims_in[t])
            put64(g, rank)
            put32(g, 0)
            put64(g, off)
            off += (rank * dims_in[t] * 4 + 31) // 32 * 32
            putstr(g, names[t] + ".lora_b")
            put32(g, 2)
            put64(g, rank)
            put64(g, dims_out[t])
            put32(g, 0)
            put64(g, off)
            off += (dims_out[t] * rank * 4 + 31) // 32 * 32
        while len(g) % 32 != 0:
            g.append(0)
        for t in range(nt):
            for q in range(rank * dims_in[t]):
                putf32(g, data[a_offs[t] + q])
            while len(g) % 32 != 0:
                g.append(0)
            for q in range(dims_out[t] * rank):
                putf32(g, data[b_offs[t] + q])
            while len(g) % 32 != 0:
                g.append(0)
        with open(gguf, "w") as f:
            f.write_bytes(Span(g))
        print("lora-synth: " + gguf + ": GGUF LoRA arch " + arch + ", " + String(2 * nt) + " tensors, " + String(len(g)) + " bytes")
