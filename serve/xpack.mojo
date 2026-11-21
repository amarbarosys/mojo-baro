"""Expert-major pack `experts.bin` (lane moe-paging P1, spec docs/moe-xpack.md).

One record per (layer, expert): the expert's gate, up and down slices of the GGUF tensors
`blk.L.ffn_{gate,up,down}_exps.weight`, byte for byte, back to back, zero padded to a 4 KiB
stride. One contiguous aligned read loads one expert. The header holds the index (offset,
stride, part sizes, ggml types, dims per layer) and one checksum per record, so a reader
needs no GGUF to find or verify an expert. Little endian. Idea (expert-major, page-aligned
store) from the Betelgeuse README; layout and code are ours.

    0    8  magic "BAROXP01"
    8    4  version (1)
    12   4  header_bytes (multiple of align; the first record starts here)
    16   4  align (4096)
    20   4  n_layers
    24   4  n_experts per layer
    28   4  n_parts (3: gate, up, down)
    32   8  file_bytes
    40   8  table_hash: xp_hash of bytes [128, 128 + 64 n_layers + 8 n_layers n_experts)
    48   4  layout (0: raw GGUF bytes)
    52   12 zero
    64   32 architecture, NUL padded (general.architecture)
    96   32 source name, NUL padded
    128  layer table, 64 B per layer:
           0  8  off    file offset of expert 0 (multiple of align; 0 when the layer has none)
           8  4  stride bytes per record (multiple of align; 0 when the layer has no routed experts)
           12 4  flags  (0)
           16 12 part_bytes[3]   gate, up, down
           28 12 part_type[3]    ggml type ids
           40 4  n_in   (hidden size)
           44 4  n_ff   (expert width)
           48 16 zero
    then  checksum table: n_layers x n_experts u64, xp_hash of the padded record (0 for an absent layer)
    zero padding to header_bytes

xp_hash: h = 0xcbf29ce484222325; for each little-endian u64 word w: h = (h ^ w) * 0x100000001b3 (mod 2^64).
"""
from std.ffi import external_call

comptime XP_ALIGN = 4096
comptime XP_HDR = 128
comptime XP_LAYER = 64
comptime XP_VERSION = 1
comptime XP_O_DIRECT = 0o40000
comptime U64P = MutPointer[Scalar[DType.uint64], MutAnyOrigin]


def xp_hash(addr: Int, nbytes: Int) -> UInt64:
    """FNV-1a over little-endian u64 words of [addr, addr + nbytes); nbytes is a multiple of 8."""
    var p = U64P(unsafe_from_address=addr)
    var h = UInt64(0xcbf29ce484222325)
    for i in range(nbytes // 8):
        h = (h ^ p[i]) * UInt64(0x100000001b3)
    return h


def xp_up(n: Int, a: Int) -> Int:
    return (n + a - 1) // a * a


def xp_get(b: List[UInt8], off: Int, n: Int) -> Int:
    var v = 0
    for k in range(n):
        v |= Int(b[off + k]) << (8 * k)
    return v


def xp_get64(b: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for k in range(8):
        v |= UInt64(b[off + k]) << UInt64(8 * k)
    return v


def xp_put(mut b: List[UInt8], off: Int, n: Int, v: Int):
    for k in range(n):
        b[off + k] = UInt8((v >> (8 * k)) & 255)


def xp_put64(mut b: List[UInt8], off: Int, v: UInt64):
    for k in range(8):
        b[off + k] = UInt8((v >> UInt64(8 * k)) & UInt64(255))


def xp_str(b: List[UInt8], off: Int, n: Int) -> String:
    var s = String()
    for k in range(n):
        if b[off + k] == 0:
            break
        s += chr(Int(b[off + k]))
    return s


struct XPack(Movable):
    """The index of an experts.bin and a read-only fd on it (O_DIRECT when `direct`)."""
    var fd: Int32
    var nl: Int
    var ne: Int
    var hdr: Int
    var file_bytes: Int
    var arch: String
    var source: String
    var off: List[Int]
    var stride: List[Int]
    var pb: List[Int]
    var pt: List[Int]
    var nin: List[Int]
    var nff: List[Int]
    var sums: List[UInt64]
    var table_hash: UInt64
    var max_stride: Int

    def __init__(out self, path: String, direct: Bool) raises:
        var head: List[UInt8]
        with open(path, "r") as f:
            head = f.read_bytes(XP_HDR)
        if len(head) < XP_HDR or xp_str(head, 0, 8) != "BAROXP01":
            raise Error("xpack: " + path + " is not a BAROXP01 expert pack")
        if xp_get(head, 8, 4) != XP_VERSION or xp_get(head, 16, 4) != XP_ALIGN or xp_get(head, 28, 4) != 3 or xp_get(head, 48, 4) != 0:
            raise Error("xpack: " + path + " has an unsupported version, align, part count or layout")
        self.hdr = xp_get(head, 12, 4)
        self.nl = xp_get(head, 20, 4)
        self.ne = xp_get(head, 24, 4)
        self.file_bytes = xp_get(head, 32, 8)
        self.table_hash = xp_get64(head, 40)
        self.arch = xp_str(head, 64, 32)
        self.source = xp_str(head, 96, 32)
        var tb = XP_LAYER * self.nl + 8 * self.nl * self.ne
        if self.hdr % XP_ALIGN != 0 or self.hdr < XP_HDR + tb:
            raise Error("xpack: header of " + path + " is smaller than its tables")
        var all: List[UInt8]
        with open(path, "r") as f:
            all = f.read_bytes(XP_HDR + xp_up(tb, 8))
        if len(all) < XP_HDR + tb:
            raise Error("xpack: short header read of " + path)
        if xp_hash(Int(all.unsafe_ptr()) + XP_HDR, xp_up(tb, 8)) != self.table_hash:
            raise Error("xpack: table hash of " + path + " does not match its header")
        self.off = List[Int]()
        self.stride = List[Int]()
        self.pb = List[Int]()
        self.pt = List[Int]()
        self.nin = List[Int]()
        self.nff = List[Int]()
        self.sums = List[UInt64]()
        self.max_stride = 0
        for il in range(self.nl):
            var b = XP_HDR + XP_LAYER * il
            var st = xp_get(all, b + 8, 4)
            var o = xp_get(all, b, 8)
            var used = 0
            for k in range(3):
                self.pb.append(xp_get(all, b + 16 + 4 * k, 4))
                self.pt.append(xp_get(all, b + 28 + 4 * k, 4))
                used += self.pb[3 * il + k]
            if st % XP_ALIGN != 0 or o % XP_ALIGN != 0 or used > st or (st > 0 and (o < self.hdr or o + st * self.ne > self.file_bytes)):
                raise Error("xpack: layer " + String(il) + " of " + path + " has an offset or stride out of bounds")
            self.off.append(o)
            self.stride.append(st)
            self.nin.append(xp_get(all, b + 40, 4))
            self.nff.append(xp_get(all, b + 44, 4))
            self.max_stride = max(self.max_stride, st)
        var sb = XP_HDR + XP_LAYER * self.nl
        for i in range(self.nl * self.ne):
            self.sums.append(xp_get64(all, sb + 8 * i))
        var cpath = path
        self.fd = external_call["open64", Int32](cpath.as_c_string_slice().unsafe_ptr(), Int32(XP_O_DIRECT if direct else 0))
        if self.fd < 0:
            raise Error("xpack: cannot open " + path + (" with O_DIRECT" if direct else ""))

    def payload(self, il: Int) -> Int:
        """Bytes of one record of layer il without its padding (gate + up + down)."""
        return self.pb[3 * il] + self.pb[3 * il + 1] + self.pb[3 * il + 2]

    def rec_off(self, il: Int, e: Int) -> Int:
        return self.off[il] + e * self.stride[il]

    def read(self, il: Int, e: Int, dst: Int) raises:
        """Blocking read of one record into dst (4 KiB aligned when the fd is O_DIRECT)."""
        var n = self.stride[il]
        var got = 0
        while got < n:
            var r = external_call["pread", Int](self.fd, dst + got, n - got, Int64(self.rec_off(il, e) + got))
            if r <= 0:
                raise Error("xpack: short read of layer " + String(il) + " expert " + String(e))
            got += r

    def check(self, il: Int, e: Int, addr: Int) -> Bool:
        """True when the padded record at addr matches the header checksum."""
        return xp_hash(addr, self.stride[il]) == self.sums[il * self.ne + e]

    def close(self):
        _ = external_call["close", Int32](self.fd)
