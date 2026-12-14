"""GGUF LoRA adapter (llama.cpp convert_lora_to_gguf output) to a BLOR01 pack for the spark engine (serve/lora.mojo).

Usage: lora-pack ADAPTER.gguf OUT.blor
Tensors blk.N.<attn_q|attn_k|attn_v|attn_output|ffn_up|ffn_down|ffn_gate>.weight.lora_a (ne [in, rank]) and .lora_b (ne [rank, out])
become one target each; f32, f16 and bf16 data is written as f32. alpha is `adapter.lora.alpha`. Any other tensor name stops the
conversion by name (a silent skip would serve a half adapter).
Build: mojo build tools/lora-pack.mojo -I tools -o OUT
"""
from std.sys import argv
from std.memory import bitcast
from gguf_reader import GGUFModel


def put16(mut b: List[UInt8], v: Int):
    b.append(UInt8(v & 255))
    b.append(UInt8((v >> 8) & 255))


def put32(mut b: List[UInt8], v: Int):
    put16(b, v & 65535)
    put16(b, (v >> 16) & 65535)


def putf32(mut b: List[UInt8], v: Float32):
    put32(b, Int(bitcast[DType.uint32, 1](v)[0]))


def kind_of(sfx: String) -> Int:
    var names: List[String] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_down", "ffn_gate"]
    for i in range(len(names)):
        if names[i] == sfx:
            return i
    return -1


def load_f32(path: String, g: GGUFModel, name: String, n: Int) raises -> List[Float32]:
    var t = g.tensor_type[name]
    var w = 4 if t == 0 else 2
    if t != 0 and t != 1 and t != 30:
        raise Error("lora-pack: tensor " + name + " has ggml type " + String(t) + "; f32, f16 and bf16 are supported")
    var f = open(path, "r")
    _ = f.seek(g.data_start + g.tensor_off[name])
    var raw = f.read_bytes(n * w)
    if len(raw) != n * w:
        raise Error("lora-pack: tensor " + name + " is truncated")
    var out = List[Float32](length=n, fill=0)
    for i in range(n):
        if t == 0:
            var bits = UInt32(raw[4 * i]) | (UInt32(raw[4 * i + 1]) << 8) | (UInt32(raw[4 * i + 2]) << 16) | (UInt32(raw[4 * i + 3]) << 24)
            out[i] = bitcast[DType.float32, 1](bits)[0]
        elif t == 30:
            var bits = (UInt32(raw[2 * i]) << 16) | (UInt32(raw[2 * i + 1]) << 24)
            out[i] = bitcast[DType.float32, 1](bits)[0]
        else:
            var hb = UInt16(raw[2 * i]) | (UInt16(raw[2 * i + 1]) << 8)
            out[i] = bitcast[DType.float16, 1](hb)[0].cast[DType.float32]()
    return out^


def main() raises:
    var a = argv()
    if len(a) != 3:
        raise Error("usage: lora-pack ADAPTER.gguf OUT.blor")
    var src = String(a[1])
    var out = String(a[2])
    var g = GGUFModel(src)
    if g.strings.get("general.type", "") != "adapter" or g.strings.get("adapter.type", "") != "lora":
        raise Error("lora-pack: " + src + " is not a GGUF LoRA adapter (general.type " + g.strings.get("general.type", "none") + ", adapter.type " + g.strings.get("adapter.type", "none") + ")")
    var alpha = Float32(g.floats.get("adapter.lora.alpha", -1.0))
    if alpha <= 0:
        raise Error("lora-pack: adapter.lora.alpha missing")
    var rank = 0
    var rec = List[UInt8]()
    var data = List[Float32]()
    var nt = 0
    for name in g.tensor_names:
        if not name.endswith(".lora_a") and not name.endswith(".lora_b"):
            raise Error("lora-pack: unexpected tensor " + name)
    for name in g.tensor_names:
        if not name.endswith(".lora_a"):
            continue
        var base = String(name[byte = 0 : name.byte_length() - 7])
        var parts = base.split(".")
        if len(parts) != 4 or String(parts[0]) != "blk" or String(parts[3]) != "weight":
            raise Error("lora-pack: tensor " + name + " is not blk.N.<name>.weight.lora_a")
        var layer = Int(parts[1])
        var kind = kind_of(String(parts[2]))
        if kind < 0:
            raise Error("lora-pack: tensor " + name + ": no LoRA kind for " + String(parts[2]) + " (spark packs take q, k, v, output, up, down, gate)")
        var bname = base + ".lora_b"
        if not g.tensor_present(bname):
            raise Error("lora-pack: " + name + " has no " + bname)
        var da = g.tensor_dims[name].copy()
        var db = g.tensor_dims[bname].copy()
        if len(da) != 2 or len(db) != 2 or da[1] != db[0]:
            raise Error("lora-pack: " + base + " lora_a ne and lora_b ne do not share the rank")
        if rank == 0:
            rank = da[1]
        elif rank != da[1]:
            raise Error("lora-pack: mixed ranks " + String(rank) + " and " + String(da[1]) + " (BLOR01 has one rank)")
        var n_in = da[0]
        var n_out = db[1]
        put16(rec, layer)
        put16(rec, kind)
        put32(rec, n_in)
        put32(rec, n_out)
        put32(rec, len(data))
        var av = load_f32(src, g, name, rank * n_in)
        for v in av:
            data.append(v)
        put32(rec, len(data))
        var bv = load_f32(src, g, bname, n_out * rank)
        for v in bv:
            data.append(v)
        nt += 1
    if nt == 0:
        raise Error("lora-pack: no lora_a tensors in " + src)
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
    print("lora-pack: " + out + ": " + String(nt) + " targets, rank " + String(rank) + ", alpha " + String(alpha) + ", " + String(len(b)) + " bytes")
