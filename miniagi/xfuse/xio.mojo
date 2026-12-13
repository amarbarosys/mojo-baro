"""xfuse file formats shared by xbridge (CPU) and xfuse (GPU): .bhid, .bemb, .xbr header, spans, sha256.

Layouts: docs/design/xfuse.md sections 4.3 (bhid), 5 (bemb), 6.4 (spans), 6.7 (xbr). Little endian.
"""
from std.collections import Dict
from std.math import sqrt, log, cos
from std.memory import bitcast
from sha256 import sha256

comptime F32P = Pointer[Float32, MutUntrackedOrigin]


def read_all(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def write_all(path: String, data: Span[UInt8, _]) raises:
    with open(path, "w") as f:
        f.write_bytes(data)


def u32_at(b: List[UInt8], o: Int) -> Int:
    return Int(b[o]) | (Int(b[o + 1]) << 8) | (Int(b[o + 2]) << 16) | (Int(b[o + 3]) << 24)


def put_u32(mut b: List[UInt8], v: Int):
    for k in range(4):
        b.append(UInt8((v >> (8 * k)) & 255))


def f32_view(b: List[UInt8], off: Int) -> F32P:
    return F32P(unsafe_from_address=Int(b.unsafe_ptr()) + off)


def hex_of(d: Span[UInt8, _]) -> String:
    comptime HEX = "0123456789abcdef"
    var o = List[UInt8](capacity=2 * len(d))
    for i in range(len(d)):
        o.append(HEX.as_bytes()[Int(d[i] >> 4)])
        o.append(HEX.as_bytes()[Int(d[i] & 15)])
    return String(unsafe_from_utf8=Span(o))


def sha256_hex(data: Span[UInt8, _]) -> String:
    var h = sha256(data)
    var o = List[UInt8](capacity=32)
    for i in range(32):
        o.append(h[i])
    return hex_of(o)


struct Bhid(Movable):
    var raw: List[UInt8]
    var n: Int
    var h: Int
    var layer: Int
    var pos0: Int
    var n_prompt: Int
    var flags: Int

    def __init__(out self, path: String) raises:
        self.raw = read_all(path)
        if len(self.raw) < 32 or self.raw[0] != 66 or self.raw[1] != 72 or self.raw[2] != 73 or self.raw[3] != 68:
            raise Error("FAIL magic: " + path + " is not a BHID file")
        if u32_at(self.raw, 4) != 1:
            raise Error("FAIL version: " + path + " bhid version " + String(u32_at(self.raw, 4)))
        self.n = u32_at(self.raw, 8)
        self.h = u32_at(self.raw, 12)
        self.layer = u32_at(self.raw, 16)
        self.pos0 = u32_at(self.raw, 20)
        self.n_prompt = u32_at(self.raw, 24)
        self.flags = u32_at(self.raw, 28)
        var want = 32 + 4 * self.n + 4 * self.n * self.h
        if len(self.raw) != want:
            raise Error("FAIL size: " + path + " is " + String(len(self.raw)) + " bytes, header says " + String(want))

    def tok(self, r: Int) -> Int:
        var v = u32_at(self.raw, 32 + 4 * r)
        return v - (1 << 32) if v >= (1 << 31) else v

    def row(self, r: Int) -> F32P:
        return f32_view(self.raw, 32 + 4 * self.n + 4 * r * self.h)


def bhid_bytes(h: Int, layer: Int, pos0: Int, n_prompt: Int, flags: Int, toks: List[Int], rows: List[Float32]) -> List[UInt8]:
    var b = List[UInt8](capacity=32 + 4 * len(toks) + 4 * len(rows))
    b.append(66)
    b.append(72)
    b.append(73)
    b.append(68)
    put_u32(b, 1)
    put_u32(b, len(toks))
    put_u32(b, h)
    put_u32(b, layer)
    put_u32(b, pos0)
    put_u32(b, n_prompt)
    put_u32(b, flags)
    for t in toks:
        put_u32(b, t & 0xFFFFFFFF)
    var p = rows.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(4 * len(rows)):
        b.append(p[unsafe_offset=i])
    return b^


def bemb_bytes(n_tok: Int, h: Int, rows: List[Float32]) -> List[UInt8]:
    var b = List[UInt8](capacity=20 + 12 * n_tok + 4 * len(rows))
    b.append(66)
    b.append(69)
    b.append(77)
    b.append(66)
    put_u32(b, 1)
    put_u32(b, n_tok)
    put_u32(b, h)
    put_u32(b, n_tok)
    for j in range(n_tok):
        put_u32(b, j)
        put_u32(b, j)
        put_u32(b, j)
    var p = rows.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(4 * len(rows)):
        b.append(p[unsafe_offset=i])
    return b^


struct Xbr(Movable):
    var raw: List[UInt8]
    var kv: Dict[String, String]
    var off: Int

    def __init__(out self, path: String) raises:
        self.raw = read_all(path)
        self.kv = Dict[String, String]()
        self.off = 0
        for i in range(len(self.raw)):
            if self.raw[i] == 10:
                self.off = i + 1
                break
        if self.off == 0:
            raise Error("FAIL header: " + path + " has no header line")
        var hdr = String(unsafe_from_utf8=Span(self.raw)[0 : self.off - 1])
        var parts = hdr.split(" ")
        if len(parts) < 3 or String(parts[0]) != "baro-xbridge" or String(parts[1]) != "v1":
            raise Error("FAIL magic: " + path + " is not a baro-xbridge v1 file")
        for i in range(2, len(parts)):
            var s = String(parts[i])
            var e = s.find("=")
            if e > 0:
                self.kv[String(s[byte=0:e])] = String(s[byte=e + 1 : s.byte_length()])
        var np = self.num("np")
        if len(self.raw) != self.off + 4 * np:
            raise Error("FAIL size: " + path + " is " + String(len(self.raw)) + " bytes, header says " + String(self.off + 4 * np))

    def get(self, k: String) raises -> String:
        if k not in self.kv:
            raise Error("FAIL header: " + k + " missing")
        return self.kv[k]

    def num(self, k: String) raises -> Int:
        return Int(self.get(k))

    def params(self) -> F32P:
        return f32_view(self.raw, self.off)


def read_spans(path: String) raises -> Tuple[List[Int], List[Int]]:
    var m = List[Int]()
    var s = List[Int]()
    var seen_m = False
    var seen_s = False
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            var xs = String(line).split(" ")
            if len(xs) == 0 or String(xs[0]) == "":
                continue
            var tag = String(xs[0])
            if tag == "m":
                seen_m = True
            elif tag == "s":
                seen_s = True
            else:
                raise Error("FAIL spans: line starts with '" + tag + "', want m or s")
            for i in range(1, len(xs)):
                if String(xs[i]) == "":
                    continue
                if tag == "m":
                    m.append(Int(String(xs[i])))
                else:
                    s.append(Int(String(xs[i])))
    if not seen_m or not seen_s:
        raise Error("FAIL spans: " + path + " needs one m line and one s line")
    return (m^, s^)


def write_f32_file(path: String, data: Span[Float32, _]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=data.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(data) * 4))


struct Rng(Movable):
    var s: UInt64

    def __init__(out self, seed: Int):
        self.s = UInt64(seed) * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019

    def next(mut self) -> UInt64:
        self.s ^= self.s << 13
        self.s ^= self.s >> 7
        self.s ^= self.s << 17
        return self.s

    def below(mut self, n: Int) -> Int:
        return Int(self.next() % UInt64(n))

    def normal(mut self) -> Float64:
        var u = (Float64(self.next() >> 11) + 1) / 9007199254740993.0
        var v = Float64(self.next() >> 11) / 9007199254740992.0
        return sqrt(-2 * log(u)) * cos(6.283185307179586 * v)


def mix(a: Int, b: Int, c: Int) -> Int:
    var x = UInt64(a) * 0x9E3779B97F4A7C15 + UInt64(b) * 0xBF58476D1CE4E5B9 + UInt64(c) * 0x94D049BB133111EB + 0x2545F4914F6CDD1D
    x ^= x >> 30
    x *= 0xBF58476D1CE4E5B9
    x ^= x >> 27
    x *= 0x94D049BB133111EB
    x ^= x >> 31
    return Int(x >> 1)


def bf16_f32(lo: UInt8, hi: UInt8) -> Float32:
    return bitcast[DType.float32](UInt32(lo) << 16 | UInt32(hi) << 24)


@fieldwise_init
struct PackEmbd(Copyable, Movable):
    var path: String
    var off: Int
    var vocab: Int
    var hs: Int


def pack_embd(pack: String) raises -> PackEmbd:
    var off = -1
    var n_elem = 0
    with open(pack + "/index.txt", "r") as f:
        for line in f.read().split("\n"):
            var x = String(line).split(" ")
            if len(x) >= 4 and String(x[0]) == "token_embd.weight":
                if String(x[1]) != "bf16":
                    raise Error("FAIL pack: token_embd.weight is " + String(x[1]) + ", want bf16")
                off = Int(String(x[2]))
                n_elem = Int(String(x[3]))
                break
    if off < 0:
        raise Error("FAIL pack: no token_embd.weight line in " + pack + "/index.txt")
    var meta = String()
    with open(pack + "/tokenizer-meta.json", "r") as f:
        meta = f.read()
    var k = meta.find("\"vocab_size\":")
    if k < 0:
        raise Error("FAIL pack: no vocab_size in " + pack + "/tokenizer-meta.json")
    var j = k + 13
    var v = 0
    while j < meta.byte_length() and (meta.as_bytes()[j] == 32 or (meta.as_bytes()[j] >= 48 and meta.as_bytes()[j] <= 57)):
        if meta.as_bytes()[j] != 32:
            v = v * 10 + Int(meta.as_bytes()[j]) - 48
        j += 1
    if v <= 0 or n_elem % v != 0:
        raise Error("FAIL pack: vocab " + String(v) + " does not divide " + String(n_elem) + " elements")
    return PackEmbd(pack + "/pack.bin", off, v, n_elem // v)


def append_f32(path: String, data: List[Float32]) raises:
    with open(path, "a") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=data.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(data) * 4))


def append_i32(path: String, data: List[Int32]) raises:
    with open(path, "a") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=data.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(data) * 4))
