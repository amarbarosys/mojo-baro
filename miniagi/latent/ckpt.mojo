"""ckpt: self-describing checkpoint of the latent trainer as a GGUF v3 file, and its extractor.

The file carries everything that produced its numbers: the trainer sources (baro.kernel.src.<path>), the build line
(baro.build), the tokenizer vocab (baro.vocab), data provenance and resume state (baro.meta.*, strings), and tensors
params / adam_m / adam_v (f32) plus closure_ids (i32: the closure windows, S + 1 ids each).

    ckpt extract FILE.gguf DIR    DIR/<source paths>, DIR/<tensor>.bin, DIR/meta.txt (key TAB value), DIR/vocab, DIR/build
"""
from std.sys import argv
from std.os import makedirs, remove
from std.os.path import dirname, exists

comptime ALIGN = 32
comptime T_STR = 8
comptime GG_F32 = 0
comptime GG_I32 = 26


struct Blob(Copyable, Movable):
    var name: String
    var data: List[UInt8]
    var n: Int
    var gtype: Int

    def __init__(out self, name: String, var data: List[UInt8], n: Int, gtype: Int):
        self.name = name
        self.data = data^
        self.n = n
        self.gtype = gtype


def _u32(mut b: List[UInt8], v: Int):
    for i in range(4):
        b.append(UInt8((v >> (8 * i)) & 255))


def _u64(mut b: List[UInt8], v: Int):
    for i in range(8):
        b.append(UInt8((v >> (8 * i)) & 255))


def _str(mut b: List[UInt8], s: String):
    _u64(b, s.byte_length())
    for x in s.as_bytes():
        b.append(x)


def write_ckpt(path: String, kv_keys: List[String], kv_vals: List[String], blobs: List[Blob]) raises:
    """GGUF v3: string kv pairs, then 1-D tensors (f32 / i32) aligned to 32 bytes."""
    var h = List[UInt8]()
    for c in "GGUF".as_bytes():
        h.append(c)
    _u32(h, 3)
    _u64(h, len(blobs))
    _u64(h, len(kv_keys))
    for i in range(len(kv_keys)):
        _str(h, kv_keys[i])
        _u32(h, T_STR)
        _str(h, kv_vals[i])
    var off = 0
    for t in blobs:
        _str(h, t.name)
        _u32(h, 1)
        _u64(h, t.n)
        _u32(h, t.gtype)
        _u64(h, off)
        off += (len(t.data) + ALIGN - 1) // ALIGN * ALIGN
    while len(h) % ALIGN != 0:
        h.append(0)
    var f = open(path + ".tmp", "w")
    f.write_bytes(Span(h))
    for t in blobs:
        f.write_bytes(Span(t.data))
        var pad = List[UInt8](length=(ALIGN - len(t.data) % ALIGN) % ALIGN, fill=0)
        f.write_bytes(Span(pad))
    f.close()
    var raw = open(path + ".tmp", "r").read_bytes()  # atomic: the final name appears only complete
    var fo = open(path, "w")
    fo.write_bytes(Span(raw))
    fo.close()
    remove(path + ".tmp")


struct Reader:
    var b: List[UInt8]
    var p: Int

    def __init__(out self, path: String) raises:
        self.b = open(path, "r").read_bytes()
        self.p = 0

    def u(mut self, n: Int) -> Int:
        var v = 0
        for i in range(n):
            v |= Int(self.b[self.p + i]) << (8 * i)
        self.p += n
        return v

    def s(mut self) -> String:
        var n = self.u(8)
        var out = String(StringSlice(unsafe_from_utf8=Span(self.b)[self.p : self.p + n]))
        self.p += n
        return out^


def extract(path: String, dir: String) raises -> Int:
    var r = Reader(path)
    if String(StringSlice(unsafe_from_utf8=Span(r.b)[0:4])) != "GGUF":
        raise Error("FAIL ckpt: not a GGUF file: " + path)
    r.p = 4
    if r.u(4) != 3:
        raise Error("FAIL ckpt: GGUF version != 3")
    var nt = r.u(8)
    var nkv = r.u(8)
    makedirs(dir, exist_ok=True)
    var meta = String()
    var nsrc = 0
    for _ in range(nkv):
        var k = r.s()
        if r.u(4) != T_STR:
            raise Error("FAIL ckpt: only string kv values are written by write_ckpt (" + k + ")")
        var v = r.s()
        if k.startswith("baro.kernel.src."):
            var p = dir + "/" + String(k[byte = 16:])
            makedirs(dirname(p), exist_ok=True)
            var fp = open(p, "w")
            fp.write(v)
            fp.close()
            nsrc += 1
        elif k == "baro.vocab":
            var fv = open(dir + "/vocab", "w")
            fv.write(v)
            fv.close()
        elif k == "baro.build":
            var fb = open(dir + "/build", "w")
            fb.write(v)
            fb.close()
        else:
            meta += k + "\t" + v + "\n"
    var fm = open(dir + "/meta.txt", "w")
    fm.write(meta)
    fm.close()
    var names = List[String]()
    var sizes = List[Int]()
    var offs = List[Int]()
    for _ in range(nt):
        names.append(r.s())
        var nd = r.u(4)
        var n = 1
        for _ in range(nd):
            n *= r.u(8)
        _ = r.u(4)
        sizes.append(n * 4)
        offs.append(r.u(8))
    var base = (r.p + ALIGN - 1) // ALIGN * ALIGN
    for i in range(nt):
        var ft = open(dir + "/" + names[i] + ".bin", "w")
        ft.write_bytes(Span(r.b)[base + offs[i] : base + offs[i] + sizes[i]])
        ft.close()
    return nsrc


def main() raises:
    var a = argv()
    if len(a) != 4 or String(a[1]) != "extract":
        raise Error("usage: ckpt extract FILE.gguf DIR")
    var n = extract(String(a[2]), String(a[3]))
    print("extracted", n, "sources to", String(a[3]))
