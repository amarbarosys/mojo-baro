"""xbridge: the CPU bridge tool of cross-family fusion (docs/design/xfuse.md 6.5). No GPU context.

  xbridge apply   BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N]    one JSON line {"rows","n_embd","ms","bridge_sha"}
  xbridge pairs   IN.bhid SPANS SPEAKER_IDS.txt DATA_DIR ITEM_ID SPLIT   append one item's aligned rows to a dataset (6.6)
  xbridge control KIND SEED N_TOK NU SPEAKER_PACK OUT.bemb          KIND = random | filler
  xbridge info    FILE                                              header of a .xbr, .bhid or .bemb
  xbridge fwd     BRIDGE.xbr ROWS.f32 N OUT.f32                     bridge output of N raw member rows (check helper)
  xbridge dump2bhid DUMP_DIR LAYER OCC IDS.txt OUT.bhid             hidden-probe-dump occurrence -> .bhid (smoke data, src=llamacpp)

Build: mojo build miniagi/xfuse/xbridge.mojo -I miniagi/xfuse -I serve -o .work/xfuse/xbridge
Exit non-zero with `FAIL <step>: <reason>` on a refusal.
"""
from std.sys import argv, exit
from std.math import sqrt, exp, tanh
from std.time import perf_counter_ns
from max.algorithm import parallelize
from xio import *
from xalign import align

comptime BN = 128
comptime NV = BN // 16
comptime TILE = 16


def gemm_rows(a: F32P, w: F32P, dst: F32P, rows: Int, k: Int, n: Int):
    var nb = n // BN

    def work(b: Int) {imm a, imm w, imm dst, imm rows, imm k, imm n}:
        var c0 = b * BN
        var acc = List[Float32](length=rows * BN, fill=0)
        var ap = acc.unsafe_ptr()
        for i in range(k):
            var wp = w.unsafe_offset(i * n + c0)
            for r in range(rows):
                var av = SIMD[DType.float32, 16](a[unsafe_offset=r * k + i])
                var rp = ap.unsafe_offset(r * BN)
                comptime for v in range(NV):
                    rp.store(v * 16, rp.load[width=16](v * 16).fma(av, wp.load[width=16](v * 16)))
        for r in range(rows):
            for c in range(BN):
                dst[unsafe_offset=r * n + c0 + c] = acc[r * BN + c]
        _ = acc^

    parallelize(work, nb)


struct Bridge(Movable):
    var x: Xbr
    var hm: Int
    var hs: Int
    var r: Int
    var layer: Int
    var nu: Float32
    var gm: F32P
    var wp: F32P
    var w1: F32P
    var w3: F32P
    var w2: F32P
    var tg: Float32

    def __init__(out self, path: String) raises:
        self.x = Xbr(path)
        self.hm = self.x.num("hm")
        self.hs = self.x.num("hs")
        self.r = self.x.num("r")
        self.layer = self.x.num("layer")
        self.nu = Float32(Float64(self.x.get("nu")))
        var np = self.x.num("np")
        var want = self.hm + self.hm * self.hs + 2 * self.hm * self.r + self.r * self.hs + 1
        if np != want:
            raise Error("FAIL size: np " + String(np) + " does not match hm hs r (" + String(want) + ")")
        if self.hs % BN != 0 or self.r % BN != 0:
            raise Error("FAIL shape: hs and r must be multiples of " + String(BN))
        var p = self.x.params()
        self.gm = p
        self.wp = p.unsafe_offset(self.hm)
        self.w1 = self.wp.unsafe_offset(self.hm * self.hs)
        self.w3 = self.w1.unsafe_offset(self.hm * self.r)
        self.w2 = self.w3.unsafe_offset(self.hm * self.r)
        self.tg = tanh(self.w2.unsafe_offset(self.r * self.hs)[0])

    def rows(self, src: List[F32P], dst: F32P):
        var n = len(src)
        var hm = self.hm
        var hs = self.hs
        var r = self.r
        var t0 = 0
        while t0 < n:
            var rows = min(TILE, n - t0)
            var m = List[Float32](length=rows * hm, fill=0)
            for i in range(rows):
                var x = src[t0 + i]
                var ss: Float32 = 0
                for c in range(hm):
                    ss += x[unsafe_offset=c] * x[unsafe_offset=c]
                var rr = 1 / sqrt(ss / Float32(hm) + 1e-6)
                for c in range(hm):
                    m[i * hm + c] = x[unsafe_offset=c] * rr * self.gm[unsafe_offset=c]
            var y = List[Float32](length=rows * hs, fill=0)
            var h1 = List[Float32](length=rows * r, fill=0)
            var h3 = List[Float32](length=rows * r, fill=0)
            var u = List[Float32](length=rows * hs, fill=0)
            gemm_rows(ptr(m), self.wp, ptr(y), rows, hm, hs)
            gemm_rows(ptr(m), self.w1, ptr(h1), rows, hm, r)
            gemm_rows(ptr(m), self.w3, ptr(h3), rows, hm, r)
            _ = m[0]
            for i in range(rows * r):
                var g = h1[i]
                h1[i] = g / (1 + exp(-g)) * h3[i]
            gemm_rows(ptr(h1), self.w2, ptr(u), rows, r, hs)
            for i in range(rows):
                var ss: Float32 = 0
                for c in range(hs):
                    var v = y[i * hs + c] + self.tg * u[i * hs + c]
                    y[i * hs + c] = v
                    ss += v * v
                var s = self.nu / max(sqrt(ss), 1e-6)
                for c in range(hs):
                    dst[unsafe_offset=(t0 + i) * hs + c] = y[i * hs + c] * s
            t0 += rows


def ptr(l: List[Float32]) -> F32P:
    return F32P(unsafe_from_address=Int(l.unsafe_ptr()))


def fail(step: String, why: String):
    print("FAIL " + step + ": " + why)
    exit(1)


def kv_arg(args: List[String], start: Int, key: String, default: Int) raises -> Int:
    for i in range(start, len(args)):
        var a = String(args[i])
        if a.startswith(key + "="):
            return Int(String(a[byte = key.byte_length() + 1 : a.byte_length()]))
    return default


def apply(args: List[String]) raises:
    var t0 = perf_counter_ns()
    var br = Bridge(String(args[2]))
    var bh = Bhid(String(args[3]))
    if bh.layer != br.layer:
        fail("layer", "bhid layer " + String(bh.layer) + " but bridge layer " + String(br.layer))
    if bh.h != br.hm:
        fail("hm", "bhid n_embd " + String(bh.h) + " but bridge hm " + String(br.hm))
    var sp = read_spans(String(args[4]))
    if len(sp[0]) != bh.n:
        fail("spans", "m line has " + String(len(sp[0])) + " offsets, bhid has " + String(bh.n) + " rows")
    var a = align(sp[0], sp[1])
    var mx = kv_arg(args, 6, "max_rows", len(a))
    var first = max(0, len(a) - mx)
    var src = List[F32P](capacity=len(a) - first)
    for j in range(first, len(a)):
        src.append(bh.row(a[j]))
    var n = len(src)
    var out = List[Float32](length=n * br.hs, fill=0)
    br.rows(src, ptr(out))
    _ = bh.n
    write_all(String(args[5]), bemb_bytes(n, br.hs, out))
    var ms = Float64(perf_counter_ns() - t0) / 1e6
    var sha = sha256_hex(br.x.raw)
    print('{"rows":' + String(n) + ',"n_embd":' + String(br.hs) + ',"ms":' + String(ms) + ',"bridge_sha":"' + sha + '"}')


def fwd(args: List[String]) raises:
    var br = Bridge(String(args[2]))
    var n = Int(String(args[4]))
    var raw = read_all(String(args[3]))
    if len(raw) != 4 * n * br.hm:
        fail("size", String(args[3]) + " is " + String(len(raw)) + " bytes, want " + String(4 * n * br.hm))
    var src = List[F32P](capacity=n)
    for i in range(n):
        src.append(f32_view(raw, 4 * i * br.hm))
    var out = List[Float32](length=n * br.hs, fill=0)
    br.rows(src, ptr(out))
    _ = raw[0]
    write_f32_file(String(args[5]), out)
    print("ok fwd", n, "rows ->", String(args[5]))


def count_lines(path: String) raises -> Int:
    var n = 0
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            if String(line).byte_length() > 0:
                n += 1
    return n


def pairs(args: List[String]) raises:
    var bh = Bhid(String(args[2]))
    var sp = read_spans(String(args[3]))
    if len(sp[0]) != bh.n:
        fail("spans", "m line has " + String(len(sp[0])) + " offsets, bhid has " + String(bh.n) + " rows")
    var ids = List[Int]()
    var idtext = String()
    with open(String(args[4]), "r") as f:
        idtext = f.read()
    for p in idtext.split(" "):
        var s = String(String(p).strip())
        if s.byte_length() > 0:
            ids.append(Int(s))
    if len(ids) != len(sp[1]):
        fail("ids", String(len(ids)) + " speaker ids but " + String(len(sp[1])) + " s offsets")
    var a = align(sp[0], sp[1])
    var dir = String(args[5])
    var item = 0
    var tsv = dir + "/items.tsv"
    try:
        item = count_lines(tsv)
    except:
        item = 0
    var rows = List[Float32](length=len(a) * bh.h, fill=0)
    var tgt = List[Int32](capacity=len(a))
    var it = List[Int32](capacity=len(a))
    for j in range(len(a)):
        var rp = bh.row(a[j])
        for c in range(bh.h):
            rows[j * bh.h + c] = rp[unsafe_offset=c]
        tgt.append(Int32(ids[j]))
        it.append(Int32(item))
    append_f32(dir + "/rows.f32", rows)
    append_i32(dir + "/tgt.i32", tgt)
    append_i32(dir + "/item.i32", it)
    with open(tsv, "a") as f:
        f.write(String(args[6]) + "\t" + String(args[7]) + "\t" + String(len(a)) + "\t" + sha256_hex(idtext.as_bytes()) + "\n")
    print("ok pairs item", item, String(args[6]), String(args[7]), len(a), "rows")


def pack_row(pe: PackEmbd, id: Int, dst: F32P) raises:
    with open(pe.path, "r") as f:
        _ = f.seek(pe.off + id * pe.hs * 2)
        var b = f.read_bytes(pe.hs * 2)
        if len(b) != pe.hs * 2:
            raise Error("FAIL pack: short read of row " + String(id))
        for c in range(pe.hs):
            dst[unsafe_offset=c] = bf16_f32(b[2 * c], b[2 * c + 1])


def space_id(pack: String) raises -> Int:
    var j = String()
    with open(pack + "/tokenizer.json", "r") as f:
        j = f.read()
    var k = j.find('"Ġ":')
    if k < 0:
        raise Error("FAIL filler: no single-space token in " + pack + "/tokenizer.json")
    var p = k + 1 + 2 + 2
    var v = 0
    while p < j.byte_length() and j.as_bytes()[p] >= 48 and j.as_bytes()[p] <= 57:
        v = v * 10 + Int(j.as_bytes()[p]) - 48
        p += 1
    return v


def control(args: List[String]) raises:
    var kind = String(args[2])
    var seed = Int(String(args[3]))
    var n = Int(String(args[4]))
    var nu = Float32(Float64(String(args[5])))
    var pe = pack_embd(String(args[6]))
    var rows = List[Float32](length=n * pe.hs, fill=0)
    if kind == "random":
        var rng = Rng(seed)
        for i in range(n):
            var ss: Float32 = 0
            for c in range(pe.hs):
                var v = Float32(rng.normal())
                rows[i * pe.hs + c] = v
                ss += v * v
            var s = nu / sqrt(ss)
            for c in range(pe.hs):
                rows[i * pe.hs + c] *= s
    elif kind == "filler":
        var id = space_id(String(args[6]))
        var one = List[Float32](length=pe.hs, fill=0)
        pack_row(pe, id, ptr(one))
        var ss: Float32 = 0
        for c in range(pe.hs):
            ss += one[c] * one[c]
        var s = nu / max(sqrt(ss), 1e-6)
        for i in range(n):
            for c in range(pe.hs):
                rows[i * pe.hs + c] = one[c] * s
        print("filler token id", id)
    else:
        fail("kind", "KIND must be random or filler, got " + kind)
    write_all(String(args[7]), bemb_bytes(n, pe.hs, rows))
    print("ok control", kind, n, "rows x", pe.hs, "->", String(args[7]))


def info(args: List[String]) raises:
    var path = String(args[2])
    var b = read_all(path)
    if len(b) < 4:
        fail("size", path + " is " + String(len(b)) + " bytes")
    var magic = String(unsafe_from_utf8=Span(b)[0:4])
    if magic == "BHID":
        var h = Bhid(path)
        print("bhid n_rows", h.n, "n_embd", h.h, "layer", h.layer, "pos0", h.pos0, "n_prompt", h.n_prompt, "flags", h.flags, "size", len(b), "expected", 32 + 4 * h.n + 4 * h.n * h.h)
    elif magic == "BEMB":
        var n = u32_at(b, 8)
        var h = u32_at(b, 12)
        var want = 20 + 12 * n + 4 * n * h
        print("bemb version", u32_at(b, 4), "n_tok", n, "n_embd", h, "n_pos", u32_at(b, 16), "size", len(b), "expected", want, "OK" if len(b) == want else "MISMATCH")
        if len(b) != want:
            exit(1)
    elif magic == "baro":
        var x = Xbr(path)
        var hdr = String(unsafe_from_utf8=Span(x.raw)[0 : x.off - 1])
        print(hdr)
        print("bridge_sha", sha256_hex(x.raw), "size", len(x.raw))
    else:
        fail("magic", path + " is none of bhid, bemb, xbr")


def dump2bhid(args: List[String]) raises:
    var dir = String(args[2])
    var layer = Int(String(args[3]))
    var occ = Int(String(args[4]))
    var ids = List[Int]()
    with open(String(args[5]), "r") as f:
        for p in f.read().split(" "):
            var s = String(String(p).strip())
            if s.byte_length() > 0:
                ids.append(Int(s))
    var name = "l_out-" + String(layer)
    var seen = 0
    var off = -1
    var nel = 0
    with open(dir + "/index.txt", "r") as f:
        for line in f.read().split("\n"):
            var x = String(line).split(" ")
            if len(x) >= 4 and String(x[0]) == name and String(x[1]) == "f32":
                if seen == occ:
                    off = Int(String(x[2]))
                    nel = Int(String(x[3]))
                    break
                seen += 1
    if off < 0:
        fail("dump", name + " occurrence " + String(occ) + " not in " + dir + "/index.txt")
    var n = len(ids)
    if n == 0 or nel % n != 0:
        fail("rows", String(nel) + " floats in the dump do not split into " + String(n) + " token rows")
    var h = nel // n
    var rows = List[Float32](length=nel, fill=0)
    with open(dir + "/data.bin", "r") as f:
        _ = f.seek(off)
        var raw = f.read_bytes(nel * 4)
        if len(raw) != nel * 4:
            fail("read", "short read in " + dir + "/data.bin")
        var p = raw.unsafe_ptr().unsafe_bitcast[Float32]()
        for i in range(nel):
            rows[i] = p[unsafe_offset=i]
    write_all(String(args[6]), bhid_bytes(h, layer, 0, n, 0, ids, rows))
    print("ok dump2bhid", name, "occ", occ, n, "rows x", h, "->", String(args[6]))


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        print("usage: xbridge apply|pairs|control|info|fwd|dump2bhid ...")
        exit(2)
    var cmd = String(args[1])
    try:
        if cmd == "apply" and len(args) >= 6:
            apply(args)
        elif cmd == "pairs" and len(args) == 8:
            pairs(args)
        elif cmd == "control" and len(args) == 8:
            control(args)
        elif cmd == "info" and len(args) == 3:
            info(args)
        elif cmd == "fwd" and len(args) == 6:
            fwd(args)
        elif cmd == "dump2bhid" and len(args) == 7:
            dump2bhid(args)
        else:
            print("usage: xbridge apply BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N] | pairs IN.bhid SPANS IDS DATA_DIR ITEM SPLIT | control KIND SEED N_TOK NU PACK OUT.bemb | info FILE")
            exit(2)
    except e:
        var m = String(e)
        print(m if m.startswith("FAIL") else "FAIL " + cmd + ": " + m)
        exit(1)
