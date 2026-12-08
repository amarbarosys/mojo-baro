"""Builds and checks the expert-major pack `experts.bin` of a MoE GGUF (format: serve/xpack.mojo).

usage: moe-xpack info FIRST_SHARD            per-layer geometry ("L il stride gate up down tg tu td"), totals
       moe-xpack build FIRST_SHARD OUT       writes OUT (set `btrfs property set DIR compression none` on its
                                             directory first: compressed extents turn O_DIRECT into buffered reads)
       moe-xpack verify OUT [FIRST_SHARD]    every record against its header checksum; with FIRST_SHARD also the
                                             geometry and every byte against the GGUF tensors
Works on any GGUF whose routed experts are the stacked tensors blk.L.ffn_{gate,up,down}_exps.weight with the
expert as the last dimension. Exit 1 and a "FAIL <step>: <reason>" line on any mismatch.
"""
from std.sys import argv, exit
from std.ffi import external_call
from std.memory import alloc
from std.os.path import basename
from std.time import perf_counter_ns
from shard_index import ShardIndex, TensorRef
from xpack import XPack, xp_hash, xp_up, xp_put, xp_put64, XP_ALIGN, XP_HDR, XP_LAYER, XP_VERSION

def part(k: Int) -> String:
    return "ffn_gate_exps.weight" if k == 0 else ("ffn_up_exps.weight" if k == 1 else "ffn_down_exps.weight")


struct Geo(Movable):
    var ix: ShardIndex
    var nl: Int
    var ne: Int
    var arch: String
    var stride: List[Int]
    var pb: List[Int]
    var pt: List[Int]
    var addr: List[Int]
    var nin: List[Int]
    var nff: List[Int]
    var hdr: Int
    var total: Int

    def __init__(out self, shard: String) raises:
        """Owns the shard mappings: the part addresses stay valid as long as the Geo lives."""
        self.ix = ShardIndex(shard)
        self.arch = self.ix.gguf.arch
        self.nl = self.ix.gguf.ints.get(self.arch + ".block_count", 0)
        self.ne = self.ix.gguf.ints.get(self.arch + ".expert_count", 0)
        if self.nl < 1 or self.ne < 1:
            raise Error("moe-xpack: " + self.arch + " has block_count " + String(self.nl) + " expert_count " + String(self.ne) + ": not a MoE GGUF")
        self.stride = List[Int]()
        self.pb = List[Int]()
        self.pt = List[Int]()
        self.addr = List[Int]()
        self.nin = List[Int]()
        self.nff = List[Int]()
        self.hdr = xp_up(XP_HDR + XP_LAYER * self.nl + 8 * self.nl * self.ne, XP_ALIGN)
        self.total = self.hdr
        for il in range(self.nl):
            var used = 0
            var have = 0
            for k in range(3):
                var name = "blk." + String(il) + "." + part(k)
                if name not in self.ix.t:
                    self.pb.append(0)
                    self.pt.append(0)
                    self.addr.append(0)
                    continue
                var r = self.ix[name]
                if len(r.dims) != 3 or r.dims[2] != self.ne or r.nbytes % self.ne != 0:
                    raise Error("moe-xpack: " + name + " is not [row, rows, " + String(self.ne) + " experts]")
                self.pb.append(r.nbytes // self.ne)
                self.pt.append(r.gtype)
                self.addr.append(r.addr)
                used += r.nbytes // self.ne
                have += 1
                if k == 0:
                    self.nin.append(r.dims[0])
                    self.nff.append(r.dims[1])
            if have != 0 and have != 3:
                raise Error("moe-xpack: layer " + String(il) + " has " + String(have) + " of 3 expert tensors")
            if have == 0:
                self.nin.append(0)
                self.nff.append(0)
            self.stride.append(xp_up(used, XP_ALIGN))
            self.total += self.stride[il] * self.ne

    def fill(self, il: Int, e: Int, dst: Int):
        """The padded record of (il, e) at dst."""
        var o = 0
        for k in range(3):
            var n = self.pb[3 * il + k]
            _ = external_call["memcpy", Int](dst + o, self.addr[3 * il + k] + e * n, n)
            o += n
        _ = external_call["memset", Int](dst + o, Int32(0), self.stride[il] - o)


def fail(step: String, why: String):
    print("FAIL " + step + ": " + why)
    exit(1)


def info(shard: String) raises:
    var g = Geo(shard)
    var lo = 0
    var hi = 0
    for il in range(g.nl):
        print("L", il, g.stride[il], g.pb[3 * il], g.pb[3 * il + 1], g.pb[3 * il + 2], g.pt[3 * il], g.pt[3 * il + 1], g.pt[3 * il + 2])
        if g.stride[il] > 0 and (lo == 0 or g.stride[il] < lo):
            lo = g.stride[il]
        hi = max(hi, g.stride[il])
    print("arch", g.arch, "layers", g.nl, "experts", g.ne, "record bytes min", lo, "max", hi, "header", g.hdr, "file bytes", g.total, "GiB", Float64(g.total) / Float64(1 << 30))


def build(shard: String, pack: String) raises:
    var g = Geo(shard)
    var hb = List[UInt8](length=g.hdr, fill=0)
    var magic = "BAROXP01"
    for i in range(8):
        hb[i] = magic.as_bytes()[i]
    xp_put(hb, 8, 4, XP_VERSION)
    xp_put(hb, 12, 4, g.hdr)
    xp_put(hb, 16, 4, XP_ALIGN)
    xp_put(hb, 20, 4, g.nl)
    xp_put(hb, 24, 4, g.ne)
    xp_put(hb, 28, 4, 3)
    xp_put(hb, 32, 8, g.total)
    var names = [g.arch, basename(shard)]
    for s in range(2):
        var b = names[s].as_bytes()
        for i in range(min(len(b), 31)):
            hb[64 + 32 * s + i] = b[i]
    var cpath = pack
    var fd = external_call["openat", Int32](Int32(-100), cpath.as_c_string_slice().unsafe_ptr(), Int32(0o1101), Int32(0o644))
    if fd < 0:
        raise Error("moe-xpack: cannot create " + pack)
    if external_call["ftruncate64", Int32](fd, Int64(g.total)) != 0:
        raise Error("moe-xpack: cannot size " + pack + " to " + String(g.total) + " bytes (disk full?)")
    var mx = 0
    for il in range(g.nl):
        mx = max(mx, g.stride[il])
    var scratch = Int(alloc[UInt64](mx // 8))
    var pos = g.hdr
    var t0 = perf_counter_ns()
    for il in range(g.nl):
        var lb = XP_HDR + XP_LAYER * il
        var st = g.stride[il]
        xp_put(hb, lb, 8, pos if st > 0 else 0)
        xp_put(hb, lb + 8, 4, st)
        for k in range(3):
            xp_put(hb, lb + 16 + 4 * k, 4, g.pb[3 * il + k])
            xp_put(hb, lb + 28 + 4 * k, 4, g.pt[3 * il + k])
        xp_put(hb, lb + 40, 4, g.nin[il])
        xp_put(hb, lb + 44, 4, g.nff[il])
        if st == 0:
            continue
        for e in range(g.ne):
            g.fill(il, e, scratch)
            xp_put64(hb, XP_HDR + XP_LAYER * g.nl + 8 * (il * g.ne + e), xp_hash(scratch, st))
            var w = 0
            while w < st:
                var r = external_call["pwrite64", Int](fd, scratch + w, st - w, Int64(pos + w))
                if r <= 0:
                    raise Error("moe-xpack: write failed at offset " + String(pos + w))
                w += r
            pos += st
        if il % 8 == 7 or il == g.nl - 1:
            print("layer", il, "written,", pos >> 20, "MiB,", Float64(pos) / 1048576.0 / (Float64(perf_counter_ns() - t0) / 1e9), "MiB/s")
    var tb = xp_up(XP_LAYER * g.nl + 8 * g.nl * g.ne, 8)
    xp_put64(hb, 40, xp_hash(Int(hb.unsafe_ptr()) + XP_HDR, tb))
    if external_call["pwrite64", Int](fd, Int(hb.unsafe_ptr()), g.hdr, Int64(0)) != g.hdr:
        raise Error("moe-xpack: header write failed")
    _ = hb[0]
    if external_call["fsync", Int32](fd) != 0 or external_call["close", Int32](fd) != 0:
        raise Error("moe-xpack: fsync/close failed")
    print("build PASS:", pack, pos, "bytes,", g.nl, "layers x", g.ne, "experts")


def verify(pack: String, shard: String) raises:
    var xp = XPack(pack, False)
    var buf = Int(alloc[UInt64](xp.max_stride // 8))
    var src = Int(alloc[UInt64](xp.max_stride // 8))
    var n = 0
    if shard != "":
        var g = Geo(shard)
        if g.nl != xp.nl or g.ne != xp.ne or g.arch != xp.arch or g.total != xp.file_bytes:
            fail("geometry", "pack " + xp.arch + " " + String(xp.nl) + "x" + String(xp.ne) + " " + String(xp.file_bytes) + " B, GGUF " + g.arch + " " + String(g.nl) + "x" + String(g.ne) + " " + String(g.total) + " B")
        for il in range(xp.nl):
            for k in range(3):
                if g.pb[3 * il + k] != xp.pb[3 * il + k] or g.pt[3 * il + k] != xp.pt[3 * il + k]:
                    fail("geometry", "layer " + String(il) + " part " + String(k) + " differs from the GGUF")
            for e in range(xp.ne if xp.stride[il] > 0 else 0):
                xp.read(il, e, buf)
                g.fill(il, e, src)
                if external_call["memcmp", Int32](buf, src, xp.stride[il]) != 0:
                    fail("bytes", "layer " + String(il) + " expert " + String(e) + " differs from the GGUF")
                if not xp.check(il, e, buf):
                    fail("checksum", "layer " + String(il) + " expert " + String(e))
                n += 1
    else:
        for il in range(xp.nl):
            for e in range(xp.ne if xp.stride[il] > 0 else 0):
                xp.read(il, e, buf)
                if not xp.check(il, e, buf):
                    fail("checksum", "layer " + String(il) + " expert " + String(e))
                n += 1
    xp.close()
    print("verify PASS:", n, "records of", pack, "match their checksums" + (" and the GGUF bytes" if shard != "" else ""))


def main() raises:
    var a = argv()
    if len(a) >= 3 and a[1] == "info":
        info(String(a[2]))
    elif len(a) >= 4 and a[1] == "build":
        build(String(a[2]), String(a[3]))
    elif len(a) >= 3 and a[1] == "verify":
        verify(String(a[2]), String(a[3]) if len(a) > 3 else String(""))
    else:
        print("usage: moe-xpack info FIRST_SHARD | build FIRST_SHARD OUT | verify OUT [FIRST_SHARD]")
        exit(2)
