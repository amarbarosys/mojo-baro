"""SuffixDecoding index (docs/design/features-lane.md item 12): an online suffix automaton over the token ids of
finished outputs (document separator -1), queried with the tail of the live context. propose() returns the
continuation of the most recent occurrence of the longest tail suffix the corpus holds. File format BSUF01:
8-byte magic, u64 count, count little-endian i32 ids."""
from std.os import getenv

comptime SUF_MAGIC = "BSUF01\x00\x00"
comptime SUF_TAIL = 32
comptime SUF_CHAIN_CAP = 4096


def _mix(src: Int, tok: Int) -> Int:
    var x = UInt64(src) * UInt64(0x9E3779B97F4A7C15) ^ (UInt64(tok + 1) * UInt64(0xC2B2AE3D27D4EB4F))
    x ^= x >> UInt64(29)
    x *= UInt64(0xBF58476D1CE4E5B9)
    x ^= x >> UInt64(32)
    return Int(x & UInt64(0x3FFFFFFFFFFFFFFF))


struct SuffixIndex(Movable):
    var ids: List[Int32]
    var slen: List[Int32]
    var link: List[Int32]
    var last: List[Int32]
    var ehead: List[Int32]
    var esrc: List[Int32]
    var etok: List[Int32]
    var enext: List[Int32]
    var elink: List[Int32]
    var table: List[Int32]
    var cur: Int
    var cap: Int
    var chain_cap: Int
    var rebuilds: Int

    def __init__(out self, cap: Int = 1000000, chain_cap: Int = SUF_CHAIN_CAP):
        self.ids = List[Int32]()
        self.slen = List[Int32]()
        self.link = List[Int32]()
        self.last = List[Int32]()
        self.ehead = List[Int32]()
        self.esrc = List[Int32]()
        self.etok = List[Int32]()
        self.enext = List[Int32]()
        self.elink = List[Int32]()
        self.table = List[Int32](length=1024, fill=-1)
        self.cur = 0
        self.cap = cap
        self.chain_cap = chain_cap
        self.rebuilds = 0
        self._reset()

    def _reset(mut self):
        self.slen.clear()
        self.link.clear()
        self.last.clear()
        self.ehead.clear()
        self.esrc.clear()
        self.etok.clear()
        self.enext.clear()
        self.elink.clear()
        self.table = List[Int32](length=1024, fill=-1)
        self.slen.append(0)
        self.link.append(-1)
        self.last.append(-1)
        self.ehead.append(-1)
        self.cur = 0

    def tokens(self) -> Int:
        return len(self.ids)

    def _find(self, s: Int, tok: Int) -> Int:
        var mask = len(self.table) - 1
        var h = _mix(s, tok) & mask
        while True:
            var e = Int(self.table[h])
            if e < 0:
                return -1
            if Int(self.esrc[e]) == s and Int(self.etok[e]) == tok:
                return e
            h = (h + 1) & mask

    def _grow_table(mut self):
        var size = len(self.table) * 2
        self.table = List[Int32](length=size, fill=-1)
        var mask = size - 1
        for e in range(len(self.esrc)):
            var h = _mix(Int(self.esrc[e]), Int(self.etok[e])) & mask
            while Int(self.table[h]) >= 0:
                h = (h + 1) & mask
            self.table[h] = Int32(e)

    def _add_edge(mut self, s: Int, tok: Int, tgt: Int):
        if (len(self.esrc) + 1) * 2 > len(self.table):
            self._grow_table()
        var e = len(self.esrc)
        self.esrc.append(Int32(s))
        self.etok.append(Int32(tok))
        self.enext.append(Int32(tgt))
        self.elink.append(self.ehead[s])
        self.ehead[s] = Int32(e)
        var mask = len(self.table) - 1
        var h = _mix(s, tok) & mask
        while Int(self.table[h]) >= 0:
            h = (h + 1) & mask
        self.table[h] = Int32(e)

    def _new_state(mut self, length: Int, link: Int, last: Int) -> Int:
        self.slen.append(Int32(length))
        self.link.append(Int32(link))
        self.last.append(Int32(last))
        self.ehead.append(-1)
        return len(self.slen) - 1

    def _extend_one(mut self, c: Int):
        var pos = len(self.ids)
        self.ids.append(Int32(c))
        var cur = self._new_state(Int(self.slen[self.cur]) + 1, -1, pos)
        var p = self.cur
        while p != -1 and self._find(p, c) < 0:
            self._add_edge(p, c, cur)
            p = Int(self.link[p])
        if p == -1:
            self.link[cur] = 0
        else:
            var q = Int(self.enext[self._find(p, c)])
            if Int(self.slen[p]) + 1 == Int(self.slen[q]):
                self.link[cur] = Int32(q)
            else:
                var clone = self._new_state(Int(self.slen[p]) + 1, Int(self.link[q]), Int(self.last[q]))
                var e = Int(self.ehead[q])
                while e >= 0:
                    self._add_edge(clone, Int(self.etok[e]), Int(self.enext[e]))
                    e = Int(self.elink[e])
                while p != -1:
                    var e2 = self._find(p, c)
                    if e2 < 0 or Int(self.enext[e2]) != q:
                        break
                    self.enext[e2] = Int32(clone)
                    p = Int(self.link[p])
                self.link[q] = Int32(clone)
                self.link[cur] = Int32(clone)
        self.cur = cur
        var s = Int(self.link[cur])
        var steps = 0
        while s > 0 and steps < self.chain_cap:
            self.last[s] = Int32(pos)
            s = Int(self.link[s])
            steps += 1

    def extend(mut self, ids: List[Int]):
        for i in range(len(ids)):
            self._extend_one(ids[i])
        self._extend_one(-1)
        if len(self.ids) > self.cap:
            self._rebuild_newest(self.cap // 2)

    def _rebuild_newest(mut self, keep: Int):
        var start = len(self.ids) - keep
        var tail = List[Int32]()
        for i in range(start, len(self.ids)):
            tail.append(self.ids[i])
        self.ids.clear()
        self._reset()
        for i in range(len(tail)):
            self._extend_one(Int(tail[i]))
        self.rebuilds += 1

    def propose(self, context: List[Int], limit: Int, min_len: Int, mut match_len: Int) -> List[Int]:
        match_len = 0
        var out = List[Int]()
        var n = len(context)
        if n == 0 or limit < 1 or len(self.ids) == 0:
            return out^
        var s = 0
        var l = 0
        for i in range(max(0, n - SUF_TAIL), n):
            var tok = context[i]
            var e = self._find(s, tok)
            while e < 0 and s != 0:
                s = Int(self.link[s])
                l = Int(self.slen[s])
                e = self._find(s, tok)
            if e >= 0:
                s = Int(self.enext[e])
                l += 1
            else:
                s = 0
                l = 0
        match_len = l
        if l < max(min_len, 1) or s == 0:
            return out^
        var end = Int(self.last[s])
        var take = min(limit, l)
        var j = end + 1
        while j < len(self.ids) and len(out) < take and self.ids[j] >= 0:
            out.append(Int(self.ids[j]))
            j += 1
        return out^

    def save(self, path: String) raises:
        var buf = List[UInt8]()
        for b in String(SUF_MAGIC).as_bytes():
            buf.append(b)
        var n = UInt64(len(self.ids))
        for k in range(8):
            buf.append(UInt8((n >> UInt64(8 * k)) & UInt64(0xFF)))
        for i in range(len(self.ids)):
            var v = UInt32(self.ids[i])
            for k in range(4):
                buf.append(UInt8((v >> UInt32(8 * k)) & UInt32(0xFF)))
        with open(path, "w") as f:
            f.write_bytes(buf)

    def load(mut self, path: String) raises -> Int:
        var raw: List[UInt8]
        with open(path, "r") as f:
            raw = f.read_bytes()
        var magic = String(SUF_MAGIC).as_bytes()
        if len(raw) < 16:
            raise Error("BSUF01: " + path + " is shorter than the 16-byte header")
        for i in range(8):
            if raw[i] != magic[i]:
                raise Error("BSUF01: " + path + " has the wrong magic")
        var n = UInt64(0)
        for k in range(8):
            n |= UInt64(raw[8 + k]) << UInt64(8 * k)
        if Int(n) * 4 != len(raw) - 16:
            raise Error("BSUF01: " + path + " header count " + String(Int(n)) + " does not match its size")
        self.ids.clear()
        self._reset()
        var from_i = max(0, Int(n) - self.cap)
        for i in range(from_i, Int(n)):
            var v = UInt32(0)
            for k in range(4):
                v |= UInt32(raw[16 + 4 * i + k]) << UInt32(8 * k)
            self._extend_one(Int(Int32(v)))
        return len(self.ids)
