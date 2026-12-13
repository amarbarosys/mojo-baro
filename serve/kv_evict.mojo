"""KV eviction policy on the spark engine (item 16): which slots survive when the window is full.

Host side only. spark.mojo scores slots with amar_attn_score (kernels/spark_feat.mojo), calls evict_select on the
score row, and compacts the cache with amar_kv_gather / amar_kv_scatter through the returned ascending keep list.
A slot is a KV row index; the rope position of a kept row never changes (K is rotated when it is appended), so
only the position of rows appended later moves by the number of dropped rows (poff in spark.mojo).
"""
from std.builtin.sort import sort
from std.memory import bitcast

comptime EV_OFF = 0
comptime EV_SNAP = 1
comptime EV_RECENT = 2
comptime EV_RANDOM = 3
comptime EV_POOL = 3


def evict_policy(name: String) raises -> Int:
    if name == "" or name == "off":
        return EV_OFF
    if name == "snap":
        return EV_SNAP
    if name == "recent":
        return EV_RECENT
    if name == "random":
        return EV_RANDOM
    raise Error("BARO_KV_EVICT=" + name + ": expected off, snap, recent or random")


def evict_name(p: Int) -> String:
    if p == EV_SNAP:
        return "snap"
    if p == EV_RECENT:
        return "recent"
    if p == EV_RANDOM:
        return "random"
    return "off"


def evict_budget(tmax: Int, keep_frac: Float64, sink: Int) -> Int:
    """Rows one eviction keeps: keep_frac of the window, at least the sinks plus one row, below the window."""
    var b = Int(Float64(tmax) * keep_frac)
    return min(max(b, sink + 2), tmax - 2)


def evict_trigger(tmax: Int) -> Int:
    """Slot count at which an eviction runs: 256 rows of room are left below the window (TMAX - 256), at most half the window of a tiny TMAX."""
    return max(tmax - 256, tmax // 2)


def evict_select(score: List[Float32], n: Int, budget: Int, sink: Int, policy: Int, seed: UInt64) -> List[Int]:
    """Ascending list of the slots in 0..n-1 that survive. budget >= n keeps all.
    snap: sinks + the newest quarter of the budget + the highest max-pooled (width 7) scores of the rest.
    recent: sinks + newest rows. random: sinks + the newest quarter + random rows of the rest (reverse arm)."""
    var keep = List[Int]()
    var b = min(budget, n)
    if b >= n:
        for i in range(n):
            keep.append(i)
        return keep^
    var s = min(sink, b)
    var r = (b - s) if policy == EV_RECENT else min(b // 4, b - s)
    var m = b - s - r
    for i in range(s):
        keep.append(i)
    var lo = s
    var hi = n - r
    if m > 0 and hi > lo:
        m = min(m, hi - lo)
        if policy == EV_SNAP:
            var keys = List[UInt64]()
            for i in range(lo, hi):
                var mx = score[i]
                for d in range(-EV_POOL, EV_POOL + 1):
                    var j = i + d
                    if j >= 0 and j < n and score[j] > mx:
                        mx = score[j]
                keys.append((UInt64(bitcast[DType.uint32, 1](mx)[0]) << 32) | UInt64(0xFFFFFFFF - i))
            sort(keys)
            for q in range(len(keys) - m, len(keys)):
                keep.append(0xFFFFFFFF - Int(keys[q] & 0xFFFFFFFF))
        else:
            var pool = List[Int]()
            for i in range(lo, hi):
                pool.append(i)
            var st = seed ^ 0x9E3779B97F4A7C15
            if st == 0:
                st = 1
            for q in range(m):
                st ^= st << 13
                st ^= st >> 7
                st ^= st << 17
                var j = q + Int(st % UInt64(len(pool) - q))
                var t = pool[q]
                pool[q] = pool[j]
                pool[j] = t
                keep.append(pool[q])
    for i in range(hi, n):
        keep.append(i)
    sort(keep)
    return keep^
