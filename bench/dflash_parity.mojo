# DFlash2 parity harness (lane-dflash2 D2c). Oracle = a D2d dump written by llama.cpp (common/speculative.cpp,
# env LLAMA_DFLASH_DUMP; branch dflash2-dump ff30654a3). Records, int32 headers, native endian:
#   'F' seq n_chunk n_embd             | i32 pos[n_chunk] | f32 feat[n_chunk * n_embd]
#   'L' seq pos0 id_last n_block cols  | f32 lattice[n_block * cols] | i32 n_result | i32 ids[n_result]
# lattice row i: [K candidate ids as floats | K x K scores, row p = predecessor p]; row 0 unused.
# Usage: dflash_parity DUMP [DUMP...]
#   step 1 (CPU): parse every record, print counts, greedy walk of each dumped lattice vs the dumped ids.
from std.sys import argv


struct Dump(Movable):
    var b: List[UInt8]
    var f_off: List[Int]  # byte offset of each F record header
    var l_off: List[Int]  # byte offset of each L record header
    var rows: Int

    def __init__(out self, path: String) raises:
        with open(path, "r") as f:
            self.b = f.read_bytes()
        self.f_off = List[Int]()
        self.l_off = List[Int]()
        self.rows = 0
        var o = 0
        while o + 16 <= len(self.b):
            var kind = self.i32(o)
            if kind == ord("F"):
                self.f_off.append(o)
                var n = self.i32(o + 8)
                self.rows += n
                o += 16 + 4 * n * (1 + self.i32(o + 12))
            elif kind == ord("L"):
                self.l_off.append(o)
                o += 24 + 4 * self.i32(o + 16) * self.i32(o + 20)
                o += 4 + 4 * self.i32(o)
            else:
                raise Error("dump: bad record kind " + String(kind) + " at byte " + String(o))
        if o != len(self.b):
            raise Error("dump: " + String(len(self.b) - o) + " trailing bytes")

    def i32(self, o: Int) -> Int:
        return Int(self.b.unsafe_ptr().unsafe_offset(o).unsafe_bitcast[Int32]()[])

    def f32(self, o: Int) -> Float32:
        return self.b.unsafe_ptr().unsafe_offset(o).unsafe_bitcast[Float32]()[]

    def lat(self, l: Int, i: Int, c: Int) -> Float32:
        """Lattice value of L record l, row i, column c."""
        var o = self.l_off[l]
        return self.f32(o + 24 + 4 * (i * self.i32(o + 20) + c))


def walk(d: Dump, l: Int, K: Int) -> List[Int]:
    """Greedy lattice walk (speculative.cpp:1419-1466, p_min 0): predecessor 0, row i picks argmax of its scores."""
    var ids = List[Int]()
    var pred = 0
    for i in range(1, d.i32(d.l_off[l] + 16)):
        var best = 0
        for j in range(1, K):
            if d.lat(l, i, K + pred * K + j) > d.lat(l, i, K + pred * K + best):
                best = j
        pred = best
        ids.append(Int(d.lat(l, i, pred)))
    return ids^


def main() raises:
    comptime K = 16
    var args = argv()
    if len(args) < 2:
        raise Error("usage: dflash_parity DUMP [DUMP...]")
    var bad = 0
    for a in range(1, len(args)):
        var d = Dump(String(args[a]))
        var maxp = 0
        for o in d.f_off:
            for i in range(d.i32(o + 8)):
                maxp = max(maxp, d.i32(o + 16 + 4 * i))
        var seen = List[Bool](length=maxp + 1, fill=False)
        for o in d.f_off:
            for i in range(d.i32(o + 8)):
                seen[d.i32(o + 16 + 4 * i)] = True
        var npos = 0
        for s in seen:
            npos += Int(s)
        var eq = 0
        var short = 0
        for l in range(len(d.l_off)):
            var o = d.l_off[l]
            var no = o + 24 + 4 * d.i32(o + 16) * d.i32(o + 20)
            var n = d.i32(no)
            short += Int(n < d.i32(o + 16) - 1)
            var w = walk(d, l, K)
            var ok = d.i32(o + 20) == K + K * K and n <= len(w)
            for i in range(min(n, len(w))):
                ok = ok and w[i] == d.i32(no + 4 + 4 * i)
            eq += Int(ok)
        bad += len(d.l_off) - eq
        print(
            "dump", args[a], "| F", len(d.f_off), "rows", d.rows, "pos", npos, "| L", len(d.l_off),
            "| walk==ids", eq, "/", len(d.l_off), "short", short,
        )
    if bad:
        raise Error("FAIL walk: " + String(bad) + " L records differ from the dumped ids")
