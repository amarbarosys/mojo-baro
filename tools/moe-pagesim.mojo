"""Replays a recorded routing trace through the two-tier expert pager (serve/xpager.mojo): no GPU, no disk.

usage: moe-pagesim SIZES TRACE TOKENS VRAM_GB RAM_GB [--fit TRACE2] [--repeat] [--promote] [--chunk N] [--topk K] [--inclusive] [--misses OUT]
  SIZES    `moe-xpack info` output (its "L il stride ..." lines give the record bytes per layer)
  TRACE    Q4X_EXPERTS file: one line per layer per token, "il id0 .. id9"; TOKENS: "TAG prompt_ids steps [use]" per
           request (use = replay only the first `use` steps of the request, default all)
  VRAM_GB  bytes of VRAM expert slots (GiB, fractions allowed); RAM_GB the same for the pinned-RAM tier
  --fit T2    a hot-expert profile is counted on trace T2 and both tiers are preloaded from it (hottest first)
  --repeat    the trace runs twice on the same tiers; pass 2 is the repeat-warm pass
  --promote   end-of-pass promotion: after each request the most used RAM experts swap with the least used VRAM ones
  --chunk N   the prompt of each request runs as layer-major forwards of N tokens (batched prefill); default 1
  --misses OUT  writes the SSD demand of the LAST pass for tools/moe-xreplay.mojo ("il e .." per layer, "T n" per forward)
  --inclusive RAM tier by recency with no device-to-host copies (default: exclusive victim cache, one copy per eviction)
Slots are uniform (the largest record), as in the engine. A routed use counts as a VRAM hit, a RAM hit or an SSD read
by where its expert was when its layer batch arrived. Lines: "pass ..." per pass, "first ..." for the first request.
"""
from std.sys import argv, exit
from std.builtin.sort import sort
from xpager import XPager, xp_rank

comptime GIB = 1 << 30


struct Stats(Copyable, Movable):
    var uses: Int
    var vhit: Int
    var rhit: Int
    var reads: Int
    var ssd: Int
    var h2d: Int
    var d2h: Int
    var tokens: Int
    var drains: Int
    var maxb: Int
    var promo: Int
    var per: List[Int]
    var log: List[String]
    var logon: Bool

    def __init__(out self):
        self.uses = 0
        self.vhit = 0
        self.rhit = 0
        self.reads = 0
        self.ssd = 0
        self.h2d = 0
        self.d2h = 0
        self.tokens = 0
        self.drains = 0
        self.maxb = 0
        self.promo = 0
        self.per = List[Int]()
        self.log = List[String]()
        self.logon = False

    def line(self, tag: String) raises -> String:
        var n = Float64(max(self.tokens, 1))
        var u = Float64(max(self.uses, 1))
        var p = self.per.copy()
        sort(p)
        var m = len(p)
        var q50 = Float64(p[m // 2]) / 1048576.0 if m > 0 else 0.0
        var q95 = Float64(p[min(m - 1, m * 95 // 100)]) / 1048576.0 if m > 0 else 0.0
        var q100 = Float64(p[m - 1]) / 1048576.0 if m > 0 else 0.0
        return (tag + " tokens " + String(self.tokens) + " vram_hit_pct " + String(100.0 * Float64(self.vhit) / u) + " ram_hit_pct " + String(100.0 * Float64(self.rhit) / u)
            + " ssd_pct " + String(100.0 * Float64(self.uses - self.vhit - self.rhit) / u) + " ssd_reads_per_token " + String(Float64(self.reads) / n)
            + " ssd_mb_per_token " + String(Float64(self.ssd) / 1048576.0 / n) + " h2d_mb_per_token " + String(Float64(self.h2d) / 1048576.0 / n)
            + " d2h_mb_per_token " + String(Float64(self.d2h) / 1048576.0 / n) + " ssd_mb_token_p50 " + String(q50) + " p95 " + String(q95) + " max " + String(q100)
            + " max_reads_one_layer " + String(self.maxb) + " drains " + String(self.drains) + " promo_mb " + String(Float64(self.promo) / 1048576.0))


def read_trace(path: String, nl: Int) raises -> List[Int]:
    var rows = List[Int]()
    var n = 0
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            var p = String(line).split(" ")
            if len(p) < 2:
                continue
            if atol(String(p[0])) != n % nl:
                raise Error("moe-pagesim: " + path + " row " + String(n) + " is layer " + String(p[0]) + ", expected " + String(n % nl))
            rows.append(len(p) - 1)
            for j in range(1, len(p)):
                rows.append(atol(String(p[j])))
            n += 1
    return rows^


def layer_batch(mut pg: XPager, mut st: Stats, rows: List[Int], k: Int, nl: Int, ne: Int, t0: Int, nt: Int, il: Int, seq: Int, stride: List[Int]) raises -> Int:
    """One layer of a forward over tokens [t0, t0 + nt): returns the SSD bytes it read."""
    var w = k + 1
    var seen = List[Bool](length=ne, fill=False)
    var miss = List[Int]()
    for t in range(t0, t0 + nt):
        var b = (t * nl + il) * w
        for j in range(1, rows[b] + 1):
            var e = rows[b + j]
            var key = il * ne + e
            pg.cnt[key] += 1
            st.uses += 1
            var sl = pg.v_get(key)
            if sl >= 0:
                st.vhit += 1
                pg.v_touch(sl, seq)
            elif pg.r_get(key) >= 0:
                st.rhit += 1
            if sl < 0 and not seen[e]:
                seen[e] = True
                miss.append(e)
    for e in miss:
        var rs = pg.r_get(il * ne + e)
        if rs >= 0:
            pg.r_up(rs, seq)
    var ssd = 0
    var nread = 0
    var done = seq - 1
    var mline = String(il)
    for e in miss:
        var key = il * ne + e
        var sl = pg.v_take(key, seq)
        if sl < 0:
            raise Error("moe-pagesim: layer " + String(il) + " routes to more experts than the VRAM tier has slots")
        var x = pg.ev
        if x >= 0 and pg.nr > 0:
            var xs = pg.r_get(x)
            if xs >= 0:
                pg.r_keep(xs)
            elif pg.excl:
                if pg.r_take(x, done, seq, True) < 0:
                    done = seq
                    st.drains += 1
                    _ = pg.r_take(x, done, seq, True)
                st.d2h += stride[x // ne]
        st.h2d += stride[il]
        if pg.r_get(key) < 0:
            ssd += stride[il]
            nread += 1
            if st.logon:
                mline += " " + String(e)
            if pg.nr > 0 and pg.r_take(key, done, seq, False) < 0:
                done = seq
                st.drains += 1
                _ = pg.r_take(key, done, seq, False)
    if st.logon and nread > 0:
        st.log.append(mline)
    st.reads += nread
    st.ssd += ssd
    st.maxb = max(st.maxb, nread)
    return ssd


def promote(mut pg: XPager, mut st: Stats, ne: Int, stride: List[Int]) raises:
    """End of pass: while a RAM-only expert has more uses than the least used VRAM resident, swap the two."""
    var up = List[Int]()
    var dn = List[Int]()
    for rs in range(pg.r_used):
        var key = pg.r_key[rs]
        if key >= 0 and key not in pg.v_of:
            up.append(pg.cnt[key] * (1 << 24) + rs)
    for sl in range(pg.v_used):
        dn.append(pg.cnt[pg.v_key[sl]] * (1 << 24) + sl)
    sort(up)
    sort(dn)
    var i = len(up) - 1
    var j = 0
    while i >= 0 and j < len(dn) and (up[i] >> 24) > (dn[j] >> 24):
        var rs = up[i] & ((1 << 24) - 1)
        var sl = dn[j] & ((1 << 24) - 1)
        var rk = pg.r_key[rs]
        var vk = pg.v_key[sl]
        _ = pg.v_of.pop(vk)
        _ = pg.r_of.pop(rk)
        pg.v_key[sl] = rk
        pg.v_of[rk] = sl
        pg.v_ref[sl] = True
        st.promo += stride[rk // ne]
        if vk in pg.r_of:
            pg.r_keep(pg.r_of[vk])
            pg.r_key[rs] = -1
            pg.r_ref[rs] = False
        else:
            pg.r_key[rs] = vk
            pg.r_of[vk] = rs
            pg.r_ref[rs] = True
            st.promo += stride[vk // ne]
        i -= 1
        j += 1


def main() raises:
    var a = argv()
    if len(a) < 6:
        print("usage: moe-pagesim SIZES TRACE TOKENS VRAM_GB RAM_GB [--fit TRACE2] [--repeat] [--promote] [--chunk N] [--topk K] [--inclusive]")
        exit(2)
    var fit = String("")
    var repeat = False
    var prom = False
    var chunk = 1
    var k = 10
    var excl = True
    var mpath = String("")
    var i = 6
    while i < len(a):
        if a[i] == "--fit":
            fit = String(a[i + 1])
            i += 1
        elif a[i] == "--repeat":
            repeat = True
        elif a[i] == "--promote":
            prom = True
        elif a[i] == "--inclusive":
            excl = False
        elif a[i] == "--misses":
            mpath = String(a[i + 1])
            i += 1
        elif a[i] == "--chunk":
            chunk = atol(String(a[i + 1]))
            i += 1
        elif a[i] == "--topk":
            k = atol(String(a[i + 1]))
            i += 1
        else:
            raise Error("moe-pagesim: unknown option " + String(a[i]))
        i += 1
    var stride = List[Int]()
    var ne = 0
    with open(String(a[1]), "r") as f:
        for line in f.read().split("\n"):
            var p = String(line).split(" ")
            if len(p) >= 3 and p[0] == "L":
                stride.append(atol(String(p[2])))
            if len(p) > 6 and p[0] == "arch":
                ne = atol(String(p[5]))
    var nl = len(stride)
    var slot = 0
    for s in stride:
        slot = max(slot, s)
    if nl == 0 or ne == 0:
        raise Error("moe-pagesim: no layer lines in " + String(a[1]))
    var rows = read_trace(String(a[2]), nl)
    var w = k + 1
    var ntok = len(rows) // (w * nl)
    var nv = Int(atof(String(a[4])) * Float64(GIB)) // slot
    var nr = Int(atof(String(a[5])) * Float64(GIB)) // slot
    var pg = XPager(nv, nr, nl * ne, excl)
    var pre = Stats()
    if fit != "":
        var fr = read_trace(fit, nl)
        var fc = List[Int](length=nl * ne, fill=0)
        for r in range(len(fr) // w):
            for j in range(1, fr[r * w] + 1):
                fc[(r % nl) * ne + fr[r * w + j]] += 1
        var order = xp_rank(fc, nl, ne)
        for key in order:
            if pg.v_used < nv * 9 // 10:
                _ = pg.v_take(key, -2)
            elif pg.r_used < nr - min(nr, 64):
                _ = pg.r_take(key, 0, -1, True)
            else:
                break
            pre.ssd += stride[key // ne]
        for sl in range(pg.v_used):
            pg.v_ref[sl] = False
        pg.cnt = fc.copy()
    print("sim: layers", nl, "experts", ne, "slot", slot, "vram_slots", nv, "ram_slots", nr, "trace_tokens", ntok, "chunk", chunk, "fit", fit if fit != "" else "none",
        "preload_gb", Float64(pre.ssd) / Float64(GIB), "promote", 1 if prom else 0, "ram_tier", "exclusive" if excl else "inclusive")
    var seq = 0
    for ps in range(2 if repeat else 1):
        var st = Stats()
        var first = Stats()
        st.logon = mpath != "" and ps == (1 if repeat else 0)
        var t = 0
        var rq = 0
        with open(String(a[3]), "r") as f:
            for line in f.read().split("\n"):
                var p = String(line).split(" ")
                if len(p) < 3:
                    continue
                var np = atol(String(p[1]))
                var steps = atol(String(p[2]))
                var use = min(steps, atol(String(p[3]))) if len(p) > 3 else steps
                if t + steps > ntok:
                    raise Error("moe-pagesim: " + String(a[3]) + " names more steps than the trace has tokens")
                var done = 0
                while done < use:
                    var nt = min(chunk, np - done) if done < np else 1
                    var ssd = 0
                    for il in range(nl):
                        seq += 1
                        ssd += layer_batch(pg, st, rows, k, nl, ne, t + done, nt, il, seq, stride)
                    for _ in range(nt):
                        st.per.append(ssd // nt)
                    if st.logon:
                        st.log.append("T " + String(nt))
                    done += nt
                    st.tokens += nt
                t += steps
                if prom:
                    promote(pg, st, ne, stride)
                if rq == 0:
                    first = st.copy()
                rq += 1
        print(first.line("first pass " + String(ps + 1)))
        print(st.line("pass " + String(ps + 1)))
        if st.logon:
            with open(mpath, "w") as f:
                f.write(String("\n").join(st.log) + "\n")
