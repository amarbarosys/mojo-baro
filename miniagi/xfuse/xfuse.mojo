"""xfuse: the bridge trainer of cross-family fusion (GPU). Spec: docs/design/xfuse.md 6.2, 6.3, 6.7, 6.8. README.md here.

  xfuse train data=DIR out=DIR [steps=300 b=512 seed=1 lr=3e-4 warmup=30 wd=0.01 clip=1 r=1024 ginit=1.0 lam=1.0 tau=0.05
              every=25 ckpt=100 shuffle=0 resume=PATH items=N f32=0]
  xfuse check data=DIR case=DIR [b= r= seed= ginit= lam= tau= shuffle= items=]   dump params.f32, grad.f32, batch.txt of step 0 (f32 GEMMs), exit
  xfuse gate0 data=DIR [b= r= seed=]    with g = 0 the output equals the linear path byte for byte, exit
  xfuse nu data=DIR                     print the median input-embedding row norm of the speaker table, exit

Model: m = rms(x) gm; y = m wp + tanh(g) (silu(m w1) * (m w3)) w2; yh = y / max(|y|, 1e-6); loss = CE(yh Eh^T / tau, s) + lam (1 - yh . Eh[s]).
Build: mojo build miniagi/xfuse/xfuse.mojo -I miniagi/xfuse -I miniagi/bridge -I miniagi/latent -I miniagi/train -I serve -o .work/xfuse/xfuse
Always under gpu-wait run --shared --vram N --timeout S.
"""
from std.sys import argv, exit
from std.ffi import c_ssize_t, external_call
from std.math import ceildiv, cos, sqrt, tanh
from std.time import perf_counter_ns
from std.os import makedirs, listdir
from std.collections import Dict
from std.builtin.sort import sort
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from ops import F, I, THREADS, grid, swiglu_fwd_k, swiglu_bwd_k
from ops import gemm as gemm32
from lops import Gemm, sumsq_k, clip_k, adamw_k, colsum_k, CH
from bkern import rmsn_fwd_k, coldot_k, ce_big_k, AT, NW, RC
from xkern import U16, embn_k, unit_fwd_k, unit_bwd_k, cosg_k, mix_k, gscale_k, dotg_k
from xio import *

comptime PI = 3.14159265358979
comptime EPS: Float32 = 1e-6


def read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def sysval(path: String) -> Int:
    try:
        return Int(String(read_text(path)).strip())
    except:
        return -1


def vram_used() -> Int:
    var best = -1
    for k in range(4):
        best = max(best, sysval("/sys/class/drm/card" + String(k) + "/device/mem_info_vram_used"))
    return best


def own_vram_mb() -> Int:
    var seen = Dict[String, Int]()
    try:
        for name in listdir("/proc/self/fdinfo"):
            var cid = String()
            var kib = 0
            try:
                for line in read_text("/proc/self/fdinfo/" + String(name)).split("\n"):
                    var l = String(line)
                    if l.startswith("drm-client-id:"):
                        cid = String(String(l[byte=14 : l.byte_length()]).strip())
                    elif l.startswith("drm-memory-vram:"):
                        kib = Int(String(String(l[byte=16 : l.byte_length()]).strip()).split(" ")[0])
            except:
                continue
            if cid != "" and kib > 0:
                seen[cid] = kib
    except:
        return -1
    var tot = 0
    for e in seen.items():
        tot += e.value
    return tot >> 10


def rss_peak() raises -> Int:
    for line in read_text("/proc/self/status").split("\n"):
        if line.startswith("VmHWM"):
            return Int(String(line).split()[1])
    return -1


def fmt(x: Float64) -> String:
    return String(Float64(Int(x * 1e5 + (0.5 if x >= 0 else -0.5))) / 1e5)


def fix12(x: Float64) -> String:
    var ip = Int(x)
    var fr = Int((x - Float64(ip)) * 1e12 + 0.5)
    if fr >= 1000000000000:
        ip += 1
        fr -= 1000000000000
    var s = String(fr)
    while s.byte_length() < 12:
        s = "0" + s
    return String(ip) + "." + s


def pread_at(fd: Int, dst: Int, nbytes: Int, off: Int) raises:
    var got = 0
    while got < nbytes:
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + got)
        var n = external_call["pread", c_ssize_t](Int32(fd), p, nbytes - got, Int64(off + got))
        if n <= 0:
            raise Error("FAIL pread: fd " + String(fd) + " at byte " + String(off + got) + ", want " + String(nbytes - got) + " more")
        got += Int(n)


def kv_parse(text: String) -> Dict[String, String]:
    var d = Dict[String, String]()
    for line in text.split("\n"):
        for tok in String(line).split(" "):
            var s = String(tok)
            var e = s.find("=")
            if e > 0:
                d[String(s[byte=0:e])] = String(s[byte=e + 1 : s.byte_length()])
    return d^


struct Data(Movable):
    var dir: String
    var meta: Dict[String, String]
    var hm: Int
    var hs: Int
    var vocab: Int
    var layer: Int
    var n: Int
    var tgt: List[Int32]
    var start: List[Int]
    var split: List[String]
    var f: FileHandle
    var fd: Int

    def __init__(out self, dir: String) raises:
        self.dir = dir
        self.meta = kv_parse(read_text(dir + "/meta.txt"))
        self.hm = Int(self.meta["hm"])
        self.hs = Int(self.meta["hs"])
        self.vocab = Int(self.meta["vocab"])
        self.layer = Int(self.meta["layer"])
        var tb = read_all(dir + "/tgt.i32")
        self.n = len(tb) // 4
        self.tgt = List[Int32](capacity=self.n)
        for i in range(self.n):
            var v = u32_at(tb, 4 * i)
            self.tgt.append(Int32(v - (1 << 32) if v >= (1 << 31) else v))
        self.start = List[Int]()
        self.split = List[String]()
        self.start.append(0)
        for line in read_text(dir + "/items.tsv").split("\n"):
            var x = String(line).split("\t")
            if len(x) >= 3:
                self.split.append(String(x[1]))
                self.start.append(self.start[len(self.start) - 1] + Int(String(x[2])))
        if self.start[len(self.start) - 1] != self.n:
            raise Error("FAIL data: items.tsv rows sum to " + String(self.start[len(self.start) - 1]) + ", tgt.i32 has " + String(self.n))
        self.f = open(dir + "/rows.f32", "r")
        self.fd = Int(self.f._get_raw_fd())
        var sz = Int(self.f.seek(0, UInt8(2)))
        if sz != 4 * self.n * self.hm:
            raise Error("FAIL data: rows.f32 is " + String(sz) + " bytes, want " + String(4 * self.n * self.hm))

    def items(self, split: String, limit: Int) -> List[Int]:
        var out = List[Int]()
        for i in range(len(self.split)):
            if self.split[i] == split and (limit <= 0 or len(out) < limit):
                out.append(i)
        return out^

    def length(self, i: Int) -> Int:
        return self.start[i + 1] - self.start[i]


struct Pool(Movable):
    var dst: List[Int]
    var src: List[Int]

    def __init__(out self, d: Data, items: List[Int], sigma: List[Int]):
        self.dst = List[Int]()
        self.src = List[Int]()
        for a in range(len(items)):
            var i = items[a]
            var s = items[sigma[a]] if len(sigma) > 0 else i
            for j in range(d.length(i)):
                self.dst.append(d.start[i] + j)
                self.src.append(d.start[s] + (j % d.length(s)))


def derange(n: Int, seed: Int) -> List[Int]:
    var rng = Rng(seed)
    var p = List[Int]()
    for i in range(n):
        p.append(i)
    for i in range(n - 1, 0, -1):
        var j = rng.below(i + 1)
        var t = p[i]
        p[i] = p[j]
        p[j] = t
    for i in range(n):
        if p[i] == i and n > 1:
            var k = (i + 1) % n
            var t = p[i]
            p[i] = p[k]
            p[k] = t
    return p^


def shift(n: Int) -> List[Int]:
    var p = List[Int]()
    for i in range(n):
        p.append((i + 1) % n)
    return p^


struct Buf(Movable):
    var b: DeviceBuffer[DType.float32]
    var p: F

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.b = ctx.enqueue_create_buffer[DType.float32](n)
        self.p = F(unsafe_from_address=Int(self.b.unsafe_ptr()))


struct IBuf(Movable):
    var b: DeviceBuffer[DType.int32]
    var p: I

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.b = ctx.enqueue_create_buffer[DType.int32](n)
        self.p = I(unsafe_from_address=Int(self.b.unsafe_ptr()))


def download(ctx: DeviceContext, src: F, n: Int) raises -> List[Float32]:
    var out = List[Float32](length=n, fill=0)
    ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=DeviceBuffer[DType.float32](ctx, src, n, owning=False))
    ctx.synchronize()
    return out^


def upload_f32(ctx: DeviceContext, dst: F, src: F32P, n: Int) raises:
    ctx.enqueue_copy(dst_buf=DeviceBuffer[DType.float32](ctx, dst, n, owning=False), src_ptr=src)
    ctx.synchronize()


struct Net(Movable):
    var hm: Int
    var hs: Int
    var r: Int
    var V: Int
    var B: Int
    var np: Int
    var npart: Int
    var inv_tau: Float32
    var lam: Float32
    var f32: Bool
    var eh: Buf
    var enrm: Buf
    var p: Buf
    var g: Buf
    var m1: Buf
    var m2: Buf
    var x: Buf
    var mn: Buf
    var rr: Buf
    var y: Buf
    var h1: Buf
    var h3: Buf
    var s: Buf
    var u: Buf
    var yh: Buf
    var ys: Buf
    var ynrm: Buf
    var z: Buf
    var dyh: Buf
    var dy: Buf
    var du: Buf
    var ds: Buf
    var dh1: Buf
    var dh3: Buf
    var dm: Buf
    var part: Buf
    var sc: Buf
    var lrow: Buf
    var hit: Buf
    var crow: Buf
    var tgt: IBuf
    var gem: Gemm
    var hx: HostBuffer[DType.float32]
    var hi: HostBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, hm: Int, hs: Int, r: Int, V: Int, B: Int, tau: Float32, lam: Float32, f32: Bool) raises:
        self.hm = hm
        self.hs = hs
        self.r = r
        self.V = V
        self.B = B
        self.np = hm + hm * hs + 2 * hm * r + r * hs + 1
        self.npart = ceildiv(self.np, CH)
        self.inv_tau = 1 / tau
        self.lam = lam
        self.f32 = f32
        self.eh = Buf(ctx, V * hs)
        self.enrm = Buf(ctx, V)
        self.p = Buf(ctx, self.np)
        self.g = Buf(ctx, self.np)
        self.m1 = Buf(ctx, self.np)
        self.m2 = Buf(ctx, self.np)
        self.x = Buf(ctx, B * hm)
        self.mn = Buf(ctx, B * hm)
        self.rr = Buf(ctx, B)
        self.y = Buf(ctx, B * hs)
        self.h1 = Buf(ctx, B * r)
        self.h3 = Buf(ctx, B * r)
        self.s = Buf(ctx, B * r)
        self.u = Buf(ctx, B * hs)
        self.yh = Buf(ctx, B * hs)
        self.ys = Buf(ctx, B * hs)
        self.ynrm = Buf(ctx, B)
        self.z = Buf(ctx, B * V)
        self.dyh = Buf(ctx, B * hs)
        self.dy = Buf(ctx, B * hs)
        self.du = Buf(ctx, B * hs)
        self.ds = Buf(ctx, B * r)
        self.dh1 = Buf(ctx, B * r)
        self.dh3 = Buf(ctx, B * r)
        self.dm = Buf(ctx, B * hm)
        self.part = Buf(ctx, max(self.npart, ceildiv(B, RC) * hm))
        self.sc = Buf(ctx, 4)
        self.lrow = Buf(ctx, B)
        self.hit = Buf(ctx, B)
        self.crow = Buf(ctx, B)
        self.tgt = IBuf(ctx, B)
        self.gem = Gemm(ctx, 16 * 1024 * 1024)
        self.hx = ctx.enqueue_create_host_buffer[DType.float32](B * hm)
        self.hi = ctx.enqueue_create_host_buffer[DType.int32](B)

    def o_wp(self) -> Int:
        return self.hm

    def o_w1(self) -> Int:
        return self.hm + self.hm * self.hs

    def o_w3(self) -> Int:
        return self.o_w1() + self.hm * self.r

    def o_w2(self) -> Int:
        return self.o_w3() + self.hm * self.r

    def o_g(self) -> Int:
        return self.np - 1

    def mm[ta: Bool, tb: Bool](self, ctx: DeviceContext, a: F, b: F, c: F, m: Int, n: Int, k: Int, acc: Bool = False) raises:
        if self.f32:
            gemm32[ta, tb](ctx, a, b, c, m, n, k, acc)
        else:
            self.gem[ta, tb](ctx, a, b, c, m, n, k, acc)

    def init_params(self, ctx: DeviceContext, seed: Int, ginit: Float32) raises:
        var rng = Rng(seed)
        var init = List[Float32](length=self.np, fill=0)
        for i in range(self.hm):
            init[i] = 1
        var sa = 1 / sqrt(Float64(self.hm))
        var sb = 1 / sqrt(Float64(self.r))
        for i in range(self.o_wp(), self.o_w2()):
            init[i] = Float32(sa * rng.normal())
        for i in range(self.o_w2(), self.o_g()):
            init[i] = Float32(sb * rng.normal())
        init[self.o_g()] = ginit
        upload_f32(ctx, self.p.p, F32P(unsafe_from_address=Int(init.unsafe_ptr())), self.np)
        _ = init[0]
        ctx.enqueue_memset(self.m1.b, 0)
        ctx.enqueue_memset(self.m2.b, 0)
        ctx.synchronize()

    def load_table(self, ctx: DeviceContext, d: Data) raises -> Float32:
        var nrm = List[Float32](length=self.V, fill=0)
        if "embd_f32" in d.meta:
            var raw = read_all(d.meta["embd_f32"])
            if len(raw) != 4 * self.V * self.hs:
                raise Error("FAIL table: " + d.meta["embd_f32"] + " is " + String(len(raw)) + " bytes, want " + String(4 * self.V * self.hs))
            var src = f32_view(raw, 0)
            var unit = List[Float32](length=self.V * self.hs, fill=0)
            for i in range(self.V):
                var ss: Float32 = 0
                for c in range(self.hs):
                    ss += src[unsafe_offset=i * self.hs + c] * src[unsafe_offset=i * self.hs + c]
                nrm[i] = sqrt(ss)
                var inv = 1 / max(nrm[i], 1e-6)
                for c in range(self.hs):
                    unit[i * self.hs + c] = src[unsafe_offset=i * self.hs + c] * inv
            _ = raw[0]
            upload_f32(ctx, self.eh.p, F32P(unsafe_from_address=Int(unit.unsafe_ptr())), self.V * self.hs)
            _ = unit[0]
        else:
            var pe = pack_embd(d.meta["speaker_pack"])
            if pe.vocab != self.V or pe.hs != self.hs:
                raise Error("FAIL table: pack has " + String(pe.vocab) + " x " + String(pe.hs) + ", data meta says " + String(self.V) + " x " + String(self.hs))
            var chunk = 8192
            var hraw = ctx.enqueue_create_host_buffer[DType.uint16](chunk * self.hs)
            var draw = ctx.enqueue_create_buffer[DType.uint16](chunk * self.hs)
            var dp = U16(unsafe_from_address=Int(draw.unsafe_ptr()))
            var f = open(pe.path, "r")
            var fd = Int(f._get_raw_fd())
            var row = 0
            while row < self.V:
                var rows = min(chunk, self.V - row)
                pread_at(fd, Int(hraw.unsafe_ptr()), rows * self.hs * 2, pe.off + row * self.hs * 2)
                ctx.enqueue_copy(dst_buf=draw, src_ptr=hraw.unsafe_ptr())
                ctx.enqueue_function[embn_k](dp, self.eh.p.unsafe_offset(row * self.hs), self.enrm.p.unsafe_offset(row), Int32(rows), Int32(self.hs),
                    grid_dim=ceildiv(rows, NW), block_dim=AT)
                ctx.synchronize()
                row += rows
            _ = f^
            nrm = download(ctx, self.enrm.p, self.V)
            _ = (hraw.unsafe_ptr(), draw.unsafe_ptr())
        var sorted = nrm.copy()
        sort(sorted)
        var med = (sorted[self.V // 2] + sorted[(self.V - 1) // 2]) / 2
        return med

    def fill(self, ctx: DeviceContext, d: Data, dst: List[Int], src: List[Int], lo: Int, n: Int) raises:
        var hp = Int(self.hx.unsafe_ptr())
        for k in range(n):
            pread_at(d.fd, hp + 4 * k * self.hm, 4 * self.hm, 4 * src[lo + k] * self.hm)
            self.hi.unsafe_ptr()[unsafe_offset=k] = d.tgt[dst[lo + k]]
        ctx.enqueue_copy(dst_buf=DeviceBuffer[DType.float32](ctx, self.x.p, n * self.hm, owning=False), src_ptr=self.hx.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=DeviceBuffer[DType.int32](ctx, self.tgt.p, n, owning=False), src_ptr=self.hi.unsafe_ptr())
        ctx.synchronize()

    def forward(self, ctx: DeviceContext, n: Int, mlp: Bool) raises:
        var hm = self.hm
        var hs = self.hs
        var r = self.r
        var p = self.p.p
        ctx.enqueue_function[rmsn_fwd_k](self.x.p, p, self.mn.p, self.rr.p, Int32(n), Int32(hm), EPS, grid_dim=ceildiv(n, NW), block_dim=AT)
        self.mm[False, False](ctx, self.mn.p, p.unsafe_offset(self.o_wp()), self.y.p, n, hs, hm)
        if mlp:
            self.mm[False, False](ctx, self.mn.p, p.unsafe_offset(self.o_w1()), self.h1.p, n, r, hm)
            self.mm[False, False](ctx, self.mn.p, p.unsafe_offset(self.o_w3()), self.h3.p, n, r, hm)
            ctx.enqueue_function[swiglu_fwd_k](self.h1.p, self.h3.p, self.s.p, Int32(n * r), grid_dim=grid(n * r), block_dim=THREADS)
            self.mm[False, False](ctx, self.s.p, p.unsafe_offset(self.o_w2()), self.u.p, n, hs, r)
            ctx.enqueue_function[mix_k](self.y.p, self.u.p, p.unsafe_offset(self.o_g()), Int32(n * hs), grid_dim=grid(n * hs), block_dim=THREADS)
        ctx.enqueue_function[unit_fwd_k](self.y.p, self.yh.p, self.ys.p, self.ynrm.p, Int32(n), Int32(hs), self.inv_tau, grid_dim=ceildiv(n, NW), block_dim=AT)
        self.mm[False, True](ctx, self.ys.p, self.eh.p, self.z.p, n, self.V, hs)

    def ce(self, ctx: DeviceContext, n: Int) raises:
        ctx.enqueue_function[ce_big_k](self.z.p, self.tgt.p, self.lrow.p, self.hit.p, Int32(n), Int32(self.V), Float32(1) / Float32(n), grid_dim=n, block_dim=AT)

    def cosine(self, ctx: DeviceContext, n: Int, upd: Bool) raises:
        ctx.enqueue_function[cosg_k](self.yh.p, self.eh.p, self.tgt.p, self.dyh.p, self.crow.p, Int32(n), Int32(self.hs), self.inv_tau, self.lam / Float32(n),
            Int32(upd), grid_dim=ceildiv(n, NW), block_dim=AT)

    def backward(self, ctx: DeviceContext, n: Int, mlp: Bool) raises:
        var hm = self.hm
        var hs = self.hs
        var r = self.r
        var p = self.p.p
        var g = self.g.p
        self.mm[False, False](ctx, self.z.p, self.eh.p, self.dyh.p, n, hs, self.V)
        self.cosine(ctx, n, True)
        ctx.enqueue_function[unit_bwd_k](self.dyh.p, self.yh.p, self.ynrm.p, self.dy.p, Int32(n), Int32(hs), grid_dim=ceildiv(n, NW), block_dim=AT)
        self.mm[True, False](ctx, self.mn.p, self.dy.p, g.unsafe_offset(self.o_wp()), hm, hs, n)
        self.mm[False, True](ctx, self.dy.p, p.unsafe_offset(self.o_wp()), self.dm.p, n, hm, hs)
        if mlp:
            ctx.enqueue_function[dotg_k](self.dy.p, self.u.p, Int32(n * hs), p.unsafe_offset(self.o_g()), g.unsafe_offset(self.o_g()), grid_dim=1, block_dim=AT)
            ctx.enqueue_function[gscale_k](self.dy.p, p.unsafe_offset(self.o_g()), self.du.p, Int32(n * hs), grid_dim=grid(n * hs), block_dim=THREADS)
            self.mm[True, False](ctx, self.s.p, self.du.p, g.unsafe_offset(self.o_w2()), r, hs, n)
            self.mm[False, True](ctx, self.du.p, p.unsafe_offset(self.o_w2()), self.ds.p, n, r, hs)
            ctx.enqueue_function[swiglu_bwd_k](self.h1.p, self.h3.p, self.ds.p, self.dh1.p, self.dh3.p, Int32(n * r), grid_dim=grid(n * r), block_dim=THREADS)
            self.mm[True, False](ctx, self.mn.p, self.dh1.p, g.unsafe_offset(self.o_w1()), hm, r, n)
            self.mm[True, False](ctx, self.mn.p, self.dh3.p, g.unsafe_offset(self.o_w3()), hm, r, n)
            self.mm[False, True](ctx, self.dh1.p, p.unsafe_offset(self.o_w1()), self.dm.p, n, hm, r, True)
            self.mm[False, True](ctx, self.dh3.p, p.unsafe_offset(self.o_w3()), self.dm.p, n, hm, r, True)
        var nc = ceildiv(n, RC)
        ctx.enqueue_function[coldot_k](self.x.p, self.dm.p, self.rr.p, self.part.p, Int32(n), Int32(hm), Int32(1), grid_dim=(nc, ceildiv(hm, AT)), block_dim=AT)
        ctx.enqueue_function[colsum_k](self.part.p, g, Int32(nc), Int32(hm), grid_dim=grid(hm), block_dim=THREADS)

    def optimize(self, ctx: DeviceContext, step: Int, lr: Float32, wd: Float32, clipn: Float32) raises:
        var t = Float64(step)
        var c1 = Float32(1 / (1 - 0.9**t))
        var c2 = Float32(1 / (1 - 0.999**t))
        ctx.enqueue_function[sumsq_k](self.g.p, self.part.p, Int32(self.np), grid_dim=grid(self.npart), block_dim=THREADS)
        ctx.enqueue_function[clip_k](self.part.p, Int32(self.npart), self.sc.p, clipn, grid_dim=1, block_dim=256)
        var p = self.p.p
        var g = self.g.p
        var m = self.m1.p
        var v = self.m2.p
        var nm = self.np - 1 - self.hm
        ctx.enqueue_function[adamw_k](p, g, m, v, self.sc.p, Int32(self.hm), lr, Float32(0.9), Float32(0.999), Float32(1e-8), Float32(0), c1, c2,
            grid_dim=grid(self.hm), block_dim=THREADS)
        ctx.enqueue_function[adamw_k](p.unsafe_offset(self.hm), g.unsafe_offset(self.hm), m.unsafe_offset(self.hm), v.unsafe_offset(self.hm), self.sc.p, Int32(nm), lr,
            Float32(0.9), Float32(0.999), Float32(1e-8), wd, c1, c2, grid_dim=grid(nm), block_dim=THREADS)
        ctx.enqueue_function[adamw_k](p.unsafe_offset(self.np - 1), g.unsafe_offset(self.np - 1), m.unsafe_offset(self.np - 1), v.unsafe_offset(self.np - 1), self.sc.p, Int32(1),
            lr, Float32(0.9), Float32(0.999), Float32(1e-8), Float32(0), c1, c2, grid_dim=1, block_dim=THREADS)


struct Stats(Copyable, Movable):
    var ce: Float64
    var top1: Float64
    var cos: Float64
    var n: Int

    def __init__(out self):
        self.ce = 0
        self.top1 = 0
        self.cos = 0
        self.n = 0

    def add(mut self, o: Stats):
        self.ce += o.ce
        self.top1 += o.top1
        self.cos += o.cos
        self.n += o.n

    def mean_ce(self) -> Float64:
        return self.ce / Float64(max(self.n, 1))

    def mean_top1(self) -> Float64:
        return self.top1 / Float64(max(self.n, 1))

    def mean_cos(self) -> Float64:
        return self.cos / Float64(max(self.n, 1))


def read_stats(ctx: DeviceContext, net: Net, n: Int) raises -> Stats:
    var l = download(ctx, net.lrow.p, n)
    var h = download(ctx, net.hit.p, n)
    var c = download(ctx, net.crow.p, n)
    var s = Stats()
    s.n = n
    for i in range(n):
        s.ce += Float64(l[i])
        s.top1 += Float64(h[i])
        s.cos += Float64(c[i])
    return s^


def evaluate(ctx: DeviceContext, net: Net, d: Data, dst: List[Int], src: List[Int]) raises -> Stats:
    var tot = Stats()
    var lo = 0
    while lo < len(dst):
        var n = min(net.B, len(dst) - lo)
        net.fill(ctx, d, dst, src, lo, n)
        net.forward(ctx, n, True)
        net.ce(ctx, n)
        net.cosine(ctx, n, False)
        tot.add(read_stats(ctx, net, n))
        lo += n
    return tot^


def header_line(net: Net, d: Data, step: Int, seed: Int, nu: Float32, tau: Float32) -> String:
    var m = d.meta.copy()
    var h = "baro-xbridge v1 step=" + String(step) + " seed=" + String(seed) + " hm=" + String(net.hm) + " hs=" + String(net.hs) + " r=" + String(net.r)
    h += " layer=" + String(d.layer) + " nu=" + fix12(Float64(nu)) + " tau=" + fix12(Float64(tau)) + " loss=align"
    h += " member=" + m.get("member", "unknown") + " speaker=" + m.get("speaker", "unknown") + " src=" + m.get("src", "unknown")
    h += " member_pack_sha=" + m.get("member_pack_sha", "unknown") + " speaker_pack_sha=" + m.get("speaker_pack_sha", "unknown")
    h += " np=" + String(net.np) + " order=gm wp w1 w3 w2 g\n"
    return h^


def write_raw(path: String, header: String, parts: List[List[Float32]]) raises:
    with open(path, "w") as f:
        f.write(header)
        for k in range(len(parts)):
            f.write_bytes(Span[UInt8](unsafe_ptr=parts[k].unsafe_ptr().unsafe_bitcast[UInt8](), length=len(parts[k]) * 4))


def finite(xs: List[Float32]) -> Bool:
    for x in xs:
        if x != x or x > 1e30 or x < -1e30:
            return False
    return True


def save_ckpt(ctx: DeviceContext, net: Net, d: Data, step: Int, seed: Int, nu: Float32, tau: Float32, odir: String) raises:
    makedirs(odir, exist_ok=True)
    var p = download(ctx, net.p.p, net.np)
    if not finite(p):
        raise Error("FAIL nan: step " + String(step) + " parameters are not finite")
    var parts = List[List[Float32]]()
    parts.append(p^)
    write_raw(odir + "/step-" + String(step) + ".xbr", header_line(net, d, step, seed, nu, tau), parts)
    var opt = List[List[Float32]]()
    opt.append(download(ctx, net.m1.p, net.np))
    opt.append(download(ctx, net.m2.p, net.np))
    write_raw(odir + "/step-" + String(step) + ".opt", "baro-xfuse-opt v1 step=" + String(step) + " seed=" + String(seed) + " np=" + String(net.np) + "\n", opt)
    print("checkpoint written to", odir + "/step-" + String(step) + ".xbr")


struct Args(Movable):
    var kv: Dict[String, String]
    var cmd: String

    def __init__(out self, a: List[String]) raises:
        self.cmd = a[1]
        self.kv = Dict[String, String]()
        for i in range(2, len(a)):
            var s = a[i]
            var e = s.find("=")
            if e <= 0:
                raise Error("FAIL arg: " + s)
            self.kv[String(s[byte=0:e])] = String(s[byte=e + 1 : s.byte_length()])

    def s(self, k: String, default: String) -> String:
        return self.kv.get(k, default)

    def i(self, k: String, default: Int) raises -> Int:
        return Int(self.kv[k]) if k in self.kv else default

    def f(self, k: String, default: Float64) raises -> Float64:
        return Float64(self.kv[k]) if k in self.kv else default


def make_net(ctx: DeviceContext, a: Args, d: Data, f32: Bool) raises -> Net:
    return Net(ctx, d.hm, d.hs, a.i("r", 1024), d.vocab, a.i("b", 512), Float32(a.f("tau", 0.05)), Float32(a.f("lam", 1.0)), f32)


def lr_at(step: Int, steps: Int, warmup: Int, lr: Float64) -> Float64:
    var f = min(1.0, Float64(step + 1) / Float64(max(warmup, 1)))
    if step >= warmup and steps > warmup:
        f = 0.5 * (1 + cos(PI * Float64(step - warmup) / Float64(steps - warmup)))
    return lr * f


def pick_batch(pool: Pool, seed: Int, step: Int, b: Int) -> Tuple[List[Int], List[Int]]:
    var dst = List[Int](capacity=b)
    var src = List[Int](capacity=b)
    for k in range(b):
        var i = mix(seed, step, k) % len(pool.dst)
        dst.append(pool.dst[i])
        src.append(pool.src[i])
    return (dst^, src^)


def train(a: Args) raises:
    var tw = perf_counter_ns()
    var d = Data(a.s("data", ""))
    var out = a.s("out", "")
    if out == "":
        raise Error("FAIL arg: out=DIR is required")
    var steps = a.i("steps", 300)
    var b = a.i("b", 512)
    var seed = a.i("seed", 1)
    var lr = a.f("lr", 3e-4)
    var warmup = a.i("warmup", 30)
    var wd = Float32(a.f("wd", 0.01))
    var clipn = Float32(a.f("clip", 1.0))
    var every = a.i("every", 25)
    var ckpt = a.i("ckpt", 100)
    var shuf = a.i("shuffle", 0) != 0
    var tau = Float32(a.f("tau", 0.05))
    var ginit = Float32(a.f("ginit", 1.0))
    var titems = d.items("train", a.i("items", 0))
    var vitems = d.items("val", 0)
    if len(titems) == 0 or len(vitems) == 0:
        raise Error("FAIL data: " + String(len(titems)) + " train items, " + String(len(vitems)) + " val items")
    var tpool = Pool(d, titems, derange(len(titems), seed + 101) if shuf else List[Int]())
    var vpool = Pool(d, vitems, List[Int]())
    var vsep = Pool(d, vitems, shift(len(vitems)))
    print("params steps", steps, "b", b, "seed", seed, "lr", lr, "warmup", warmup, "wd", wd, "clip", clipn, "r", a.i("r", 1024), "lam", a.f("lam", 1.0), "tau", tau,
          "ginit", ginit, "shuffle", Int(shuf), "train_items", len(titems), "train_rows", len(tpool.dst), "val_items", len(vitems), "val_rows", len(vpool.dst),
          "hm", d.hm, "hs", d.hs, "vocab", d.vocab, "src", d.meta.get("src", "unknown"), "f32", a.i("f32", 0))
    var base = vram_used()
    var ctx = DeviceContext()
    var net = make_net(ctx, a, d, a.i("f32", 0) != 0)
    var nu = net.load_table(ctx, d)
    if "nu" in d.meta:
        var want = Float64(d.meta["nu"])
        if abs(Float64(nu) - want) > 1e-4 * want:
            raise Error("FAIL nu: table median " + String(nu) + " but meta.txt says " + d.meta["nu"])
    print("nu", fix12(Float64(nu)), "np", net.np, "vram_after_table_MB", vram_used() >> 20)
    var step0 = 0
    var resume = a.s("resume", "")
    if resume != "":
        var ob = read_all(resume)
        var nl = 0
        for i in range(len(ob)):
            if ob[i] == 10:
                nl = i + 1
                break
        var hk = kv_parse(String(unsafe_from_utf8=Span(ob)[0 : nl - 1]))
        step0 = Int(hk["step"])
        if Int(hk["np"]) != net.np or Int(hk["seed"]) != seed or len(ob) != nl + 8 * net.np:
            raise Error("FAIL resume: " + resume + " does not match np " + String(net.np) + " seed " + String(seed))
        var xb = Xbr(String(resume[byte = 0 : resume.byte_length() - 4]) + ".xbr")
        if xb.num("step") != step0 or xb.num("np") != net.np:
            raise Error("FAIL resume: the .xbr next to " + resume + " is at another step")
        upload_f32(ctx, net.p.p, xb.params(), net.np)
        upload_f32(ctx, net.m1.p, f32_view(ob, nl), net.np)
        upload_f32(ctx, net.m2.p, f32_view(ob, nl + 4 * net.np), net.np)
        _ = ob[0]
        _ = xb.off
        print("resumed from", resume, "at step", step0)
    else:
        net.init_params(ctx, seed, ginit)
    var vram_peak = vram_used()
    var own_peak = own_vram_mb()
    var first_val = 0.0
    var last_val = 0.0
    var tr_last = Stats()
    var gn = List[Float32](length=2, fill=0)
    var train_ns = 0
    var done = step0
    if step0 == 0:
        var v0 = evaluate(ctx, net, d, vpool.dst, vpool.src)
        var s0 = evaluate(ctx, net, d, vsep.dst, vsep.src)
        first_val = v0.mean_ce()
        var pb0 = pick_batch(tpool, seed, 0, b)
        var t00 = evaluate(ctx, net, d, pb0[0], pb0[1])
        print("step 0 lr 0 train_loss", fmt(t00.mean_ce() + Float64(net.lam) * (1 - t00.mean_cos())), "train_ce", fmt(t00.mean_ce()), "train_top1", fmt(t00.mean_top1()), "val_loss", fmt(v0.mean_ce() + Float64(net.lam) * (1 - v0.mean_cos())), "val_ce", fmt(v0.mean_ce()), "val_top1", fmt(v0.mean_top1()),
              "val_cos", fmt(v0.mean_cos()), "sep", fmt(s0.mean_ce() - v0.mean_ce()), "tanh_g", fmt(0.0), "gnorm nan clip nan ms_step nan")
    for step in range(step0, steps):
        var t0 = perf_counter_ns()
        var pb = pick_batch(tpool, seed, step, b)
        net.fill(ctx, d, pb[0], pb[1], 0, b)
        ctx.enqueue_memset(net.g.b, 0)
        net.forward(ctx, b, True)
        net.ce(ctx, b)
        net.backward(ctx, b, True)
        var lr_now = lr_at(step, steps, warmup, lr)
        net.optimize(ctx, step + 1, Float32(lr_now), wd, clipn)
        ctx.synchronize()
        tr_last = read_stats(ctx, net, b)
        ctx.enqueue_copy(dst_ptr=gn.unsafe_ptr(), src_buf=DeviceBuffer[DType.float32](ctx, net.sc.p, 2, owning=False))
        ctx.synchronize()
        train_ns += Int(perf_counter_ns() - t0)
        done = step + 1
        var tl = tr_last.mean_ce()
        if tl != tl or gn[0] != gn[0] or tl > 1e30:
            raise Error("FAIL nan: step " + String(step + 1) + " loss " + String(tl) + " gnorm " + String(gn[0]))
        var last = step + 1 == steps
        if (step + 1) % every == 0 or last:
            var v = evaluate(ctx, net, d, vpool.dst, vpool.src)
            var s = evaluate(ctx, net, d, vsep.dst, vsep.src)
            var gp = download(ctx, net.p.p.unsafe_offset(net.o_g()), 1)
            var th = Float64(gp[0])
            var thv = Float64(tanh(Float32(th)))
            last_val = v.mean_ce()
            var tloss = tl + Float64(net.lam) * (1 - tr_last.mean_cos())
            print("step", step + 1, "lr", fmt(lr_now * 1e3) + "e-3", "train_loss", fmt(tloss), "train_ce", fmt(tl), "train_top1", fmt(tr_last.mean_top1()),
                  "val_loss", fmt(v.mean_ce() + Float64(net.lam) * (1 - v.mean_cos())), "val_ce", fmt(v.mean_ce()), "val_top1", fmt(v.mean_top1()), "val_cos", fmt(v.mean_cos()),
                  "sep", fmt(s.mean_ce() - v.mean_ce()), "tanh_g", fmt(thv), "gnorm", fmt(Float64(gn[0])), "clip", fmt(Float64(gn[1])),
                  "ms_step", fmt(Float64(train_ns) / 1e6 / Float64(done - step0)))
            vram_peak = max(vram_peak, vram_used())
            own_peak = max(own_peak, own_vram_mb())
        if ckpt > 0 and (step + 1) % ckpt == 0 and not last:
            save_ckpt(ctx, net, d, step + 1, seed, nu, tau, out)
    ctx.synchronize()
    save_ckpt(ctx, net, d, done, seed, nu, tau, out)
    vram_peak = max(vram_peak, vram_used())
    own_peak = max(own_peak, own_vram_mb())
    var sec = Float64(train_ns) / 1e9
    var ran = max(done - step0, 1)
    print("RESULT steps", done, "ran", done - step0, "train_sec", fmt(sec), "ms_per_step", fmt(sec * 1000 / Float64(ran)), "rows_per_s", fmt(Float64(ran * b) / max(sec, 1e-9)),
          "val_ce_first", fmt(first_val), "val_ce_last", fmt(last_val), "vram_own_peak_MB", own_peak, "vram_card_peak_MB", vram_peak >> 20,
          "rss_peak_MB", rss_peak() >> 10, "wall_sec", fmt(Float64(perf_counter_ns() - tw) / 1e9))
    _ = (net.p.b, net.g.b, net.eh.b)


def check(a: Args) raises:
    var d = Data(a.s("data", ""))
    var cdir = a.s("case", "")
    var seed = a.i("seed", 1)
    var b = a.i("b", 512)
    var ginit = Float32(a.f("ginit", 0.3))
    var titems = d.items("train", a.i("items", 0))
    var shuf = a.i("shuffle", 0) != 0
    var tpool = Pool(d, titems, derange(len(titems), seed + 101) if shuf else List[Int]())
    var ctx = DeviceContext()
    var net = make_net(ctx, a, d, True)
    var nu = net.load_table(ctx, d)
    net.init_params(ctx, seed, ginit)
    var pb = pick_batch(tpool, seed, 0, b)
    net.fill(ctx, d, pb[0], pb[1], 0, b)
    ctx.enqueue_memset(net.g.b, 0)
    net.forward(ctx, b, True)
    net.ce(ctx, b)
    net.backward(ctx, b, True)
    ctx.synchronize()
    var st = read_stats(ctx, net, b)
    var p = download(ctx, net.p.p, net.np)
    write_f32_file(cdir + "/params.f32", Span(p))
    write_f32_file(cdir + "/grad.f32", Span(download(ctx, net.g.p, net.np)))
    var acts: List[String] = ["yh", "dyh", "dy", "dm", "u", "mn", "z", "eh"]
    var aptr: List[F] = [net.yh.p, net.dyh.p, net.dy.p, net.dm.p, net.u.p, net.mn.p, net.z.p, net.eh.p]
    var alen: List[Int] = [b * d.hs, b * d.hs, b * d.hs, b * d.hm, b * d.hs, b * d.hm, b * d.vocab, d.vocab * d.hs]
    for k in range(len(acts)):
        if (acts[k] == "z" or acts[k] == "eh") and d.vocab > 4096:
            continue
        write_f32_file(cdir + "/act-" + acts[k] + ".f32", Span(download(ctx, aptr[k], alen[k])))
    var bt = String("dst")
    var bs = String("src")
    for k in range(b):
        bt += " " + String(pb[0][k])
        bs += " " + String(pb[1][k])
    with open(cdir + "/batch.txt", "w") as f:
        f.write(bt + "\n" + bs + "\nhm " + String(d.hm) + "\nhs " + String(d.hs) + "\nr " + String(net.r) + "\nvocab " + String(d.vocab) + "\ntau " + String(1 / net.inv_tau) + "\nlam " + String(net.lam) +
                "\nce " + String(st.mean_ce()) + "\ncos " + String(st.mean_cos()) + "\ntop1 " + String(st.mean_top1()) + "\nnu " + String(nu) + "\n")
    print("CHECK written to", cdir, "ce", st.mean_ce(), "cos", st.mean_cos(), "top1", st.mean_top1())
    _ = (net.p.b, net.g.b, net.eh.b)


def gate0(a: Args) raises:
    var d = Data(a.s("data", ""))
    var seed = a.i("seed", 1)
    var b = a.i("b", 512)
    var titems = d.items("train", 0)
    var tpool = Pool(d, titems, List[Int]())
    var ctx = DeviceContext()
    var net = make_net(ctx, a, d, a.i("f32", 0) != 0)
    _ = net.load_table(ctx, d)
    net.init_params(ctx, seed, 0.0)
    var pb = pick_batch(tpool, seed, 0, b)
    net.fill(ctx, d, pb[0], pb[1], 0, b)
    net.forward(ctx, b, True)
    ctx.synchronize()
    var full = download(ctx, net.yh.p, b * d.hs)
    net.forward(ctx, b, False)
    ctx.synchronize()
    var lin = download(ctx, net.yh.p, b * d.hs)
    var bad = 0
    for i in range(len(full)):
        bad += Int(full[i].to_bits() != lin[i].to_bits())
    print("GATE0 rows", b, "mismatch", bad, "of", len(full))
    print("GATE0", "PASS" if bad == 0 else "FAIL")
    if bad != 0:
        raise Error("FAIL gate0: " + String(bad) + " of " + String(len(full)) + " output elements differ")
    _ = (net.p.b, net.eh.b)


def nu_cmd(a: Args) raises:
    var d = Data(a.s("data", ""))
    var ctx = DeviceContext()
    var net = Net(ctx, d.hm, d.hs, 64, d.vocab, 1, 0.05, 1, True)
    print("nu", fix12(Float64(net.load_table(ctx, d))))
    _ = net.eh.b


def main() raises:
    var av = List[String]()
    for x in argv():
        av.append(String(x))
    if len(av) < 2:
        print("usage: xfuse train|check|gate0|nu data=DIR ...")
        exit(2)
    try:
        var a = Args(av)
        if a.cmd == "train":
            train(a)
        elif a.cmd == "check":
            check(a)
        elif a.cmd == "gate0":
            gate0(a)
        elif a.cmd == "nu":
            nu_cmd(a)
        else:
            print("usage: xfuse train|check|gate0|nu data=DIR ...")
            exit(2)
    except e:
        var m = String(e)
        print(m if m.startswith("FAIL") else "FAIL xfuse: " + m)
        exit(1)
