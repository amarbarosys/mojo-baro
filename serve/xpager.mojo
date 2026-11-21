"""Two-tier expert residency policy (lane moe-paging P2/P4): VRAM slots, then pinned-RAM slots, then the SSD pack.

Policy only: no GPU and no I/O here. The caller (serve/q4x.mojo, tools/moe-pagesim.mojo) executes what a call
decides, so the engine and the replay simulator run the same code.

  VRAM tier  clock (second chance). A slot touched in the current layer (pin == the caller's layer sequence) is
             never a victim: a routed expert cannot be overwritten before its GEMM.
  RAM tier   clock over pinned host slots, in one of two modes:
             excl (exclusive victim cache): an expert evicted from VRAM keeps (or gets, by a device-to-host copy)
             a RAM slot; a RAM slot whose expert was just copied up to VRAM is a duplicate with its ref bit clear,
             so duplicates are the first RAM victims and the tiers hold distinct experts under pressure. It costs one
             device-to-host copy per VRAM eviction.
             inclusive (excl False): every expert enters through a RAM slot and stays there by recency; a VRAM
             eviction copies nothing and the expert survives only while its RAM slot does.
             `busy` is the caller's stream epoch of the last copy that reads or writes the slot; the host may not
             overwrite it (an SSD read) before the stream has drained past that epoch.
  counts     uses per expert key (layer * n_experts + id): the hot-expert profile (xp_profile_*).
"""
from std.collections import Dict
from std.ffi import external_call


struct XPager(Movable):
    var nv: Int
    var nr: Int
    var excl: Bool
    var v_of: Dict[Int, Int]
    var v_key: List[Int]
    var v_ref: List[Bool]
    var v_pin: List[Int]
    var v_hand: Int
    var v_used: Int
    var r_of: Dict[Int, Int]
    var r_key: List[Int]
    var r_ref: List[Bool]
    var r_busy: List[Int]
    var r_hand: Int
    var r_used: Int
    var cnt: List[Int]
    var ev: Int
    var rev: Int
    var c_vhit: Int
    var c_rhit: Int
    var c_read: Int
    var c_d2h: Int
    var c_drop: Int

    def __init__(out self, nv: Int, nr: Int, nkeys: Int, excl: Bool):
        self.nv = nv
        self.nr = nr
        self.excl = excl
        self.v_of = Dict[Int, Int]()
        self.v_key = List[Int](length=nv, fill=-1)
        self.v_ref = List[Bool](length=nv, fill=False)
        self.v_pin = List[Int](length=nv, fill=-1)
        self.v_hand = 0
        self.v_used = 0
        self.r_of = Dict[Int, Int]()
        self.r_key = List[Int](length=nr, fill=-1)
        self.r_ref = List[Bool](length=nr, fill=False)
        self.r_busy = List[Int](length=nr, fill=-1)
        self.r_hand = 0
        self.r_used = 0
        self.cnt = List[Int](length=nkeys, fill=0)
        self.ev = -1
        self.rev = -1
        self.c_vhit = 0
        self.c_rhit = 0
        self.c_read = 0
        self.c_d2h = 0
        self.c_drop = 0

    def v_get(self, key: Int) -> Int:
        return self.v_of.get(key, -1)

    def r_get(self, key: Int) -> Int:
        return self.r_of.get(key, -1)

    def v_touch(mut self, sl: Int, pin: Int):
        self.v_ref[sl] = True
        self.v_pin[sl] = pin

    def v_take(mut self, key: Int, pin: Int) raises -> Int:
        """A VRAM slot for `key`, pinned at `pin`. self.ev = the key it evicted (-1: the slot was free).
        -1 when every slot is pinned at `pin` (the cache is smaller than one layer's routed set)."""
        var sl = -1
        self.ev = -1
        if self.v_used < self.nv:
            sl = self.v_used
            self.v_used += 1
        else:
            for _ in range(2 * self.nv + 1):
                var h = self.v_hand
                self.v_hand = (h + 1) % self.nv
                if self.v_pin[h] == pin:
                    continue
                if self.v_ref[h]:
                    self.v_ref[h] = False
                    continue
                sl = h
                break
            if sl < 0:
                return -1
            self.ev = self.v_key[sl]
            if self.ev >= 0:
                _ = self.v_of.pop(self.ev)
        self.v_key[sl] = key
        self.v_of[key] = sl
        self.v_ref[sl] = True
        self.v_pin[sl] = pin
        return sl

    def v_drop(mut self, sl: Int) raises:
        """Forget what slot sl holds (a failed fill)."""
        if self.v_key[sl] >= 0:
            _ = self.v_of.pop(self.v_key[sl])
        self.v_key[sl] = -1
        self.v_ref[sl] = False
        self.v_pin[sl] = -1

    def r_take(mut self, key: Int, done: Int, busy: Int, fresh: Bool) raises -> Int:
        """A RAM slot for `key`, marked busy until epoch `busy`. Never a slot busy past `done`. fresh = the slot is the
        only copy (a victim saved from VRAM): ref set. Otherwise it is a duplicate of a VRAM resident: ref clear.
        self.rev = the key it evicted (-1: none). -1 when no slot is free of pending copies: drain the stream, retry."""
        var rs = -1
        self.rev = -1
        if self.nr == 0:
            return -1
        if self.r_used < self.nr:
            rs = self.r_used
            self.r_used += 1
        else:
            for _ in range(2 * self.nr + 1):
                var h = self.r_hand
                self.r_hand = (h + 1) % self.nr
                if self.r_busy[h] > done:
                    continue
                if self.r_ref[h]:
                    self.r_ref[h] = False
                    continue
                rs = h
                break
            if rs < 0:
                return -1
            self.rev = self.r_key[rs]
            if self.rev >= 0:
                _ = self.r_of.pop(self.rev)
                if self.rev not in self.v_of:
                    self.c_drop += 1
        self.r_key[rs] = key
        self.r_of[key] = rs
        self.r_ref[rs] = fresh or not self.excl
        self.r_busy[rs] = busy
        return rs

    def r_up(mut self, rs: Int, busy: Int):
        """The slot's expert is being copied up to VRAM, busy until `busy`: a duplicate (first to go) when excl."""
        self.r_ref[rs] = not self.excl
        self.r_busy[rs] = busy

    def r_keep(mut self, rs: Int):
        """VRAM evicted the expert whose copy is still in slot rs: it is the only copy again."""
        self.r_ref[rs] = True

    def resident(self, key: Int) -> Int:
        """2 in VRAM, 1 in RAM only, 0 on SSD only."""
        if key in self.v_of:
            return 2
        return 1 if key in self.r_of else 0


def xp_rank(cnt: List[Int], nl: Int, ne: Int) -> List[Int]:
    """Keys by use count, most used first within each layer, layers interleaved by rank: a cut at any length keeps
    every layer's top experts (same order as tools/q4x-warm.mojo). Unused experts are left out."""
    var per = List[List[Int]]()
    for il in range(nl):
        var ids = List[Int]()
        for e in range(ne):
            if cnt[il * ne + e] > 0:
                ids.append(e)
        for i in range(1, len(ids)):
            var x = ids[i]
            var j = i - 1
            while j >= 0 and cnt[il * ne + ids[j]] < cnt[il * ne + x]:
                ids[j + 1] = ids[j]
                j -= 1
            ids[j + 1] = x
        per.append(ids^)
    var order = List[Int]()
    for r in range(ne):
        for il in range(nl):
            if r < len(per[il]):
                order.append(il * ne + per[il][r])
    return order^


def xp_profile_write(path: String, cnt: List[Int], nl: Int, ne: Int) raises:
    """Hot-expert profile: "BAROXPF1 nl ne" then one line "il id count" per used expert, hottest first."""
    var s = "BAROXPF1 " + String(nl) + " " + String(ne) + "\n"
    for key in xp_rank(cnt, nl, ne):
        s += String(key // ne) + " " + String(key % ne) + " " + String(cnt[key]) + "\n"
    with open(path + ".tmp", "w") as f:
        f.write(s)
    var a = path + ".tmp"
    var b = path
    if external_call["rename", Int32](a.as_c_string_slice().unsafe_ptr(), b.as_c_string_slice().unsafe_ptr()) != 0:
        raise Error("xpager: cannot rename " + a + " to " + b)


def xp_profile_read(path: String, nl: Int, ne: Int) raises -> List[Int]:
    var cnt = List[Int](length=nl * ne, fill=0)
    var first = True
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            var p = String(line).split(" ")
            if first:
                first = False
                if len(p) != 3 or String(p[0]) != "BAROXPF1" or atol(String(p[1])) != nl or atol(String(p[2])) != ne:
                    raise Error("xpager: " + path + " is not a BAROXPF1 profile of " + String(nl) + " x " + String(ne))
                continue
            if len(p) < 3:
                continue
            var il = atol(String(p[0]))
            var e = atol(String(p[1]))
            if il < 0 or il >= nl or e < 0 or e >= ne:
                raise Error("xpager: profile line out of range: " + String(line))
            cnt[il * ne + e] = atol(String(p[2]))
    return cnt^
