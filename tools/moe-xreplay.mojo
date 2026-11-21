"""Storage replay: reads the SSD demand of a paging run from experts.bin with O_DIRECT io_uring, no GPU.

usage: moe-xreplay PACK MISSES [--qd N] [--check]
  PACK    experts.bin (serve/xpack.mojo)
  MISSES  `moe-pagesim --misses` output: "il e0 e1 .." = the records one layer reads at once, "T n" = end of a
          forward over n tokens
  --qd N  reads in flight at most (default 64; a layer's reads go out together, in waves of N)
  --check verifies every record against its header checksum (outside the timed part)
O_DIRECT bypasses the page cache, so every run is a cold read of the device. Prints disk wait per token (the sum of
its layers' read waves) as mean, p50, p95, max, and the device rate. Ends "replay PASS" or "FAIL <step>: <reason>".
"""
from std.sys import argv, exit
from std.builtin.sort import sort
from std.time import perf_counter_ns
from xpack import XPack
from xring import XRing, xr_pages


def main() raises:
    var a = argv()
    if len(a) < 3:
        print("usage: moe-xreplay PACK MISSES [--qd N] [--check]")
        exit(2)
    var qd = 64
    var check = False
    var i = 3
    while i < len(a):
        if a[i] == "--qd":
            qd = atol(String(a[i + 1]))
            i += 1
        elif a[i] == "--check":
            check = True
        i += 1
    var xp = XPack(String(a[1]), True)
    var ring = XRing(qd)
    var buf = xr_pages(qd * xp.max_stride)
    var per = List[Int]()
    var waves = List[Int]()
    var tok_ns = 0
    var reads = 0
    var nbytes = 0
    var tokens = 0
    var bad = 0
    var tags = List[Int]()
    var res = List[Int]()
    with open(String(a[2]), "r") as f:
        for line in f.read().split("\n"):
            var p = String(line).split(" ")
            if len(p) < 2:
                continue
            if p[0] == "T":
                var nt = atol(String(p[1]))
                for _ in range(nt):
                    per.append(tok_ns // nt)
                tokens += nt
                tok_ns = 0
                continue
            var il = atol(String(p[0]))
            var j = 1
            while j < len(p):
                var n = min(qd, len(p) - j)
                var t0 = perf_counter_ns()
                for s in range(n):
                    ring.read(Int(xp.fd), buf + s * xp.max_stride, xp.stride[il], xp.rec_off(il, atol(String(p[j + s]))), s)
                tags.clear()
                res.clear()
                ring.drain(tags, res)
                var dt = Int(perf_counter_ns() - t0)
                tok_ns += dt
                waves.append(dt)
                for r in res:
                    if r != xp.stride[il]:
                        print("FAIL read: layer", il, "returned", r, "of", xp.stride[il], "bytes")
                        exit(1)
                if check:
                    for s in range(n):
                        if not xp.check(il, atol(String(p[j + s])), buf + s * xp.max_stride):
                            bad += 1
                reads += n
                nbytes += n * xp.stride[il]
                j += n
    if bad > 0:
        print("FAIL checksum:", bad, "of", reads, "records")
        exit(1)
    var tot = 0
    for v in per:
        tot += v
    sort(per)
    sort(waves)
    var m = len(per)
    var w = len(waves)
    if m == 0 or w == 0:
        print("FAIL input: no reads in", a[2])
        exit(1)
    print("replay: tokens", tokens, "reads", reads, "gb", Float64(nbytes) / 1e9, "disk_s", Float64(tot) / 1e9, "gb_per_s", Float64(nbytes) / Float64(max(tot, 1)),
        "disk_ms_per_token mean", Float64(tot) / 1e6 / Float64(m), "p50", Float64(per[m // 2]) / 1e6, "p95", Float64(per[min(m - 1, m * 95 // 100)]) / 1e6, "max", Float64(per[m - 1]) / 1e6,
        "wave_ms p50", Float64(waves[w // 2]) / 1e6, "p95", Float64(waves[min(w - 1, w * 95 // 100)]) / 1e6, "qd", qd, "checked", 1 if check else 0)
    print("replay PASS")
