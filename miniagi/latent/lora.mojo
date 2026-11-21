"""Low-rank experts for the latent trainer (sleep consolidation, arXiv 2606.03979).

Per layer and per target matrix W [in, out] (t = 0 w1 gate, 1 w3 up, 2 w2 down, 3 wo; the forward is x W):
    y = x W + s sum_e g_e (x A_e) B_e,   s = alpha / r,   A_e [in, r] (stored transposed: AT_e [r, in]), B_e [r, out]
A random U(-1/sqrt(in), 1/sqrt(in)) (the PEFT default), B = 0: the model starts as the base, logit for logit.
Routed (nopt = E + null > 1): per token g = softmax over the top-k of the router logits x_ffn R (x_ffn = the FFN input n2,
R [D, EP], column c = option c); null = 1 makes option 0 the base path (no delta, "router over {base path, expert}"),
expert e is option null + e. Unrouted (E = 1, null = 0): g = 1, plain LoRA, and the experts fold into W (merge).
Flat layout of the expert vector, per layer l: R [D, EP] when routed, then per target in t order (only the chosen ones):
AT [E r, in] then B [E r, out]; expert e owns rows [e r, (e + 1) r) of both (contiguous, so one expert can be frozen
or exported alone). PyTorch: lora_A.weight [r, in] = AT_e, lora_B.weight [out, r] = B_e^T, router.weight [nopt, D] = R^T.
"""
from std.math import ceildiv, exp, sqrt, log, cos
from max.gpu import block_idx, thread_idx, global_idx
from max.gpu.primitives import warp
from max.gpu.host import DeviceContext, DeviceBuffer
from ops import F, THREADS, grid
from lops import DM, H16, cast16_k, tr16h_k, TT

comptime EP = 8  # router columns (options), padded: dwg_k needs N % 8 == 0
comptime XRCH = 512  # router dW rows per partial


def tname(t: Int) -> String:
    return String("w1") if t == 0 else (String("w3") if t == 1 else (String("w2") if t == 2 else String("wo")))


def xgate_k[T: DType](u: F, g: F, y: MutPointer[Scalar[T], MutUntrackedOrigin], n32: Int32, er32: Int32, r32: Int32, off32: Int32, s: Float32, rt32: Int32):
    """y = s g_e u (u [n, E r] fp32, expert e = column // r, option off + e of the gate row): the gated, scaled low-rank code."""
    var i = global_idx.x
    var er = Int(er32)
    if i >= Int(n32) * er:
        return
    var v = u[unsafe_offset=i] * s
    if rt32 != 0:
        v *= g[unsafe_offset=(i // er) * EP + Int(off32) + (i % er) // Int(r32)]
    y[unsafe_offset=i] = v.cast[T]()


def xgbwd_k[T: DType](t: F, u: F, g: F, tq: MutPointer[Scalar[T], MutUntrackedOrigin], dg: F, n32: Int32, e32: Int32, r32: Int32, off32: Int32,
        s: Float32, rt32: Int32, acc32: Int32):
    """One thread per (row, expert): tq = s g_e t (t = dy B^T [n, E r]); routed: dg[row, off + e] (+)= s sum_j t u (the gate's gradient)."""
    var idx = global_idx.x
    var ne = Int(e32)
    if idx >= Int(n32) * ne:
        return
    var i = idx // ne
    var e = idx % ne
    var r = Int(r32)
    var er = ne * r
    var ge: Float32 = 1
    if rt32 != 0:
        ge = g[unsafe_offset=i * EP + Int(off32) + e]
    var d: Float32 = 0
    for j in range(r):
        var c = i * er + e * r + j
        var tv = t[unsafe_offset=c]
        d += tv * u[unsafe_offset=c]
        tq[unsafe_offset=c] = (tv * s * ge).cast[T]()
    if rt32 != 0:
        var o = i * EP + Int(off32) + e
        dg[unsafe_offset=o] = (dg[unsafe_offset=o] if acc32 != 0 else 0) + s * d


def xrfwd_k[T: DType](x: MutPointer[Scalar[T], MutUntrackedOrigin], rw: F, g: F, n32: Int32, nopt32: Int32, topk32: Int32):
    """Router, one wave per row: logits x R ([D] . [D, EP]), softmax over the top-k options, 0 elsewhere (g [n, EP])."""
    var row = global_idx.x // 32
    var lane = Int(thread_idx.x) % 32
    if row >= Int(n32):
        return
    var acc = SIMD[DType.float32, EP](0)
    for d in range(lane, DM, 32):
        var xv = x[unsafe_offset=row * DM + d].cast[DType.float32]()
        comptime for e in range(EP):
            acc[e] += xv * rw[unsafe_offset=d * EP + e]
    comptime for e in range(EP):
        acc[e] = warp.sum(acc[e])
    if lane != 0:
        return
    var nopt = Int(nopt32)
    var sel = SIMD[DType.float32, EP](0)
    var mx: Float32 = -3.0e38
    for _ in range(Int(topk32)):
        var b = -1
        for e in range(nopt):
            if sel[e] == 0 and (b < 0 or acc[e] > acc[b]):
                b = e
        sel[b] = 1
        mx = max(mx, acc[b])
    var z: Float32 = 0
    for e in range(nopt):
        if sel[e] != 0:
            z += exp(acc[e] - mx)
    for e in range(EP):
        g[unsafe_offset=row * EP + e] = exp(acc[e] - mx) / z if e < nopt and sel[e] != 0 else 0


def xrbwd_k(g: F, dg: F, dl: F, n32: Int32):
    """Softmax backward over the selected options: dl_e = g_e (dg_e - sum_j g_j dg_j); unselected options (g = 0) get 0."""
    var i = global_idx.x
    if i >= Int(n32):
        return
    var s: Float32 = 0
    for e in range(EP):
        s += g[unsafe_offset=i * EP + e] * dg[unsafe_offset=i * EP + e]
    for e in range(EP):
        var ge = g[unsafe_offset=i * EP + e]
        dl[unsafe_offset=i * EP + e] = ge * (dg[unsafe_offset=i * EP + e] - s)


def xrdx_k(dl: F, rw: F, dx: F, n32: Int32):
    """dx[i, d] += sum_e dl[i, e] R[d, e] (the router's input gradient into the FFN input)."""
    var idx = global_idx.x
    if idx >= Int(n32) * DM:
        return
    var i = idx // DM
    var d = idx % DM
    var s: Float32 = 0
    comptime for e in range(EP):
        s += dl[unsafe_offset=i * EP + e] * rw[unsafe_offset=d * EP + e]
    dx[unsafe_offset=idx] = dx[unsafe_offset=idx] + s


def xrdw_k[T: DType](x: MutPointer[Scalar[T], MutUntrackedOrigin], dl: F, part: F, n32: Int32):
    """Router dW partials: part[c, d, e] = sum over rows [c XRCH, (c + 1) XRCH) of x[i, d] dl[i, e]; colsum_k adds them up in order."""
    var idx = global_idx.x
    var c = idx // DM
    var d = idx % DM
    var n = Int(n32)
    if c * XRCH >= n:
        return
    var acc = SIMD[DType.float32, EP](0)
    for i in range(c * XRCH, min(n, (c + 1) * XRCH)):
        var xv = x[unsafe_offset=i * DM + d].cast[DType.float32]()
        comptime for e in range(EP):
            acc[e] += xv * dl[unsafe_offset=i * EP + e]
    comptime for e in range(EP):
        part[unsafe_offset=(c * DM + d) * EP + e] = acc[e]


struct XRng(Movable):
    var s: UInt64

    def __init__(out self, seed: Int):
        self.s = UInt64(seed) * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019

    def next(mut self) -> UInt64:
        self.s += 0x9E3779B97F4A7C15
        var z = self.s
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def unif(mut self) -> Float64:
        return Float64(self.next() >> 11) / 9007199254740992.0

    def normal(mut self) -> Float64:
        var u1 = max(self.unif(), 1e-300)
        return sqrt(-2 * log(u1)) * cos(6.283185307179586 * self.unif())


struct Experts(Movable):
    """The expert vector, its gradient and Adam moments, bf16 copies, and per layer the forward activations kept for backward."""
    var r: Int
    var E: Int
    var null: Int
    var nopt: Int
    var topk: Int
    var rt: Bool  # router on (default: E > 1 or null); off with E > 1 = every expert always on (K6a: foldable)
    var tm: Int  # target mask: 1 w1, 2 w3, 4 w2, 8 wo
    var alpha: Float64
    var s: Float32
    var on: Bool  # False: the expert path is skipped (the teacher pass, and every run without experts)
    var L: Int
    var FF: Int
    var SR: Int
    var NX: Int
    var LX: Int  # expert floats per layer
    var xb: DeviceBuffer[DType.float32]
    var xg: DeviceBuffer[DType.float32]
    var xm: DeviceBuffer[DType.float32]
    var xv: DeviceBuffer[DType.float32]
    var x16: DeviceBuffer[DType.bfloat16]  # bf16 copy of xb (adamw16_k keeps it)
    var xt16: DeviceBuffer[DType.bfloat16]  # bf16 transposes: A [in, E r] at AT's offset, B^T [out, E r] at B's
    var act: DeviceBuffer[DType.float32]  # per layer: gates [SR, EP] (routed), per target u [SR, E r] then u' [SR, E r]
    var scr: DeviceBuffer[DType.float32]  # t [SR, E r], t' [SR, E r], dg [SR, EP], dl [SR, EP], router dW partials

    def __init__(out self, ctx: DeviceContext) raises:
        self.r = 0
        self.E = 0
        self.null = 0
        self.nopt = 0
        self.topk = 0
        self.rt = False
        self.tm = 0
        self.alpha = 0
        self.s = 0
        self.on = False
        self.L = 0
        self.FF = 0
        self.SR = 0
        self.NX = 0
        self.LX = 0
        self.xb = ctx.enqueue_create_buffer[DType.float32](1)
        self.xg = ctx.enqueue_create_buffer[DType.float32](1)
        self.xm = ctx.enqueue_create_buffer[DType.float32](1)
        self.xv = ctx.enqueue_create_buffer[DType.float32](1)
        self.x16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
        self.xt16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
        self.act = ctx.enqueue_create_buffer[DType.float32](1)
        self.scr = ctx.enqueue_create_buffer[DType.float32](1)

    def routed(self) -> Bool:
        return self.rt

    def er(self) -> Int:
        return self.E * self.r

    def has(self, t: Int) -> Bool:
        return (self.tm >> t) & 1 != 0

    def tin(self, t: Int) -> Int:
        return self.FF if t == 2 else DM

    def tout(self, t: Int) -> Int:
        return self.FF if t < 2 else DM

    def nt(self) -> Int:
        var k = 0
        for t in range(4):
            k += Int(self.has(t))
        return k

    def rofs(self, l: Int) -> Int:
        return l * self.LX

    def aofs(self, l: Int, t: Int) -> Int:
        var o = l * self.LX + (DM * EP if self.routed() else 0)
        for q in range(t):
            if self.has(q):
                o += self.er() * (self.tin(q) + self.tout(q))
        return o

    def bofs(self, l: Int, t: Int) -> Int:
        return self.aofs(l, t) + self.er() * self.tin(t)

    def slot(self, t: Int) -> Int:
        var k = 0
        for q in range(t):
            k += Int(self.has(q))
        return k

    def nblocks(self) -> Int:
        """Parameter blocks, per layer: the router (routed), then per target AT and B (the gradient gates' unit)."""
        return self.L * (Int(self.routed()) + 2 * self.nt())

    def block(self, j: Int) -> Tuple[Int, Int, String]:
        """Offset, length and name of block j."""
        var nbl = Int(self.routed()) + 2 * self.nt()
        var l = j // nbl
        var k = j % nbl
        if self.routed() and k == 0:
            return (self.rofs(l), DM * EP, "L" + String(l) + ".router")
        k -= Int(self.routed())
        var t = 0
        var seen = -1
        for q in range(4):
            if self.has(q):
                seen += 1
                if seen == k // 2:
                    t = q
                    break
        if k % 2 == 0:
            return (self.aofs(l, t), self.er() * self.tin(t), "L" + String(l) + "." + tname(t) + ".AT")
        return (self.bofs(l, t), self.er() * self.tout(t), "L" + String(l) + "." + tname(t) + ".B")

    def lact(self) -> Int:
        return (self.SR * EP if self.routed() else 0) + self.nt() * 2 * self.SR * self.er()

    def gates(self, l: Int) -> F:
        return F(unsafe_from_address=Int(self.act.unsafe_ptr())).unsafe_offset(l * self.lact())

    def uraw(self, l: Int, t: Int) -> F:
        return self.gates(l).unsafe_offset((self.SR * EP if self.routed() else 0) + self.slot(t) * 2 * self.SR * self.er())

    def ugat(self, l: Int, t: Int) -> F:
        return self.uraw(l, t).unsafe_offset(self.SR * self.er())

    def tbuf(self) -> F:
        return F(unsafe_from_address=Int(self.scr.unsafe_ptr()))

    def tqbuf(self) -> F:
        return self.tbuf().unsafe_offset(self.SR * self.er())

    def dgbuf(self) -> F:
        return self.tbuf().unsafe_offset(2 * self.SR * self.er())

    def dlbuf(self) -> F:
        return self.dgbuf().unsafe_offset(self.SR * EP)

    def rpart(self) -> F:
        return self.dlbuf().unsafe_offset(self.SR * EP)

    def wpart(self) -> F:
        """Split-K scratch of the expert dW launches: [E r, max(in, out)]."""
        return self.rpart().unsafe_offset(ceildiv(self.SR, XRCH) * DM * EP)

    def p(self) -> F:
        return F(unsafe_from_address=Int(self.xb.unsafe_ptr()))

    def gp(self) -> F:
        return F(unsafe_from_address=Int(self.xg.unsafe_ptr()))

    def cfg(self) -> String:
        """The shape line resume and xinit compare (alpha included: it scales every delta)."""
        var t = String()
        for q in range(4):
            if self.has(q):
                t += ("," if t != "" else "") + tname(q)
        return ("r " + String(self.r) + " E " + String(self.E) + " null " + String(self.null) + " topk " + String(self.topk) + " router " + String(Int(self.rt)) + " targets " + t +
                " alpha " + String(self.alpha) + " L " + String(self.L) + " D " + String(DM) + " FF " + String(self.FF) + " nx " + String(self.NX))

    def setup(mut self, ctx: DeviceContext, r: Int, E: Int, null: Int, topk: Int, tm: Int, alpha: Float64, L: Int, FF: Int, SR: Int, seed: Int, bstd: Float64, rt: Int = -1) raises:
        """Shapes, buffers and the init (A random, B zero or N(0, bstd^2) for the gradient gate, R N(0, 0.02^2))."""
        if r < 8 or r % 8 != 0 or E < 1 or null < 0 or null > 1 or E + null > EP or tm < 1 or tm > 15:
            raise Error("FAIL experts: xr a multiple of 8 >= 8, 1 <= xe, xe + xnull <= " + String(EP) + ", targets from w1,w3,w2,wo (xr " + String(r) + " xe " + String(E) + ")")
        self.r = r
        self.E = E
        self.null = null
        self.nopt = E + null
        self.topk = topk if topk > 0 else self.nopt
        if self.topk > self.nopt:
            raise Error("FAIL experts: xtopk " + String(topk) + " > options " + String(self.nopt))
        self.rt = self.nopt > 1 if rt < 0 else rt == 1
        if not self.rt and (null != 0 or topk > 0):
            raise Error("FAIL experts: xrt=0 (every expert always on) takes no xnull or xtopk")
        if self.rt and self.nopt < 2:
            raise Error("FAIL experts: a router needs two options (xe >= 2 or xnull=1)")
        self.tm = tm
        if self.routed() and self.has(3):
            raise Error("FAIL experts: a routed wo expert needs a router on the attention input (not built); route the FFN only")
        self.alpha = alpha if alpha > 0 else Float64(r)
        self.s = Float32(self.alpha / Float64(r))
        self.L = L
        self.FF = FF
        self.SR = SR
        if self.routed() and tm & 7 == 0:
            raise Error("FAIL experts: a router needs an FFN target (w1, w3 or w2)")
        self.LX = (DM * EP if self.routed() else 0)
        for q in range(4):
            if self.has(q):
                self.LX += self.er() * (self.tin(q) + self.tout(q))
        self.NX = L * self.LX
        self.on = True
        self.xb = ctx.enqueue_create_buffer[DType.float32](self.NX)
        self.xg = ctx.enqueue_create_buffer[DType.float32](self.NX)
        self.xm = ctx.enqueue_create_buffer[DType.float32](self.NX)
        self.xv = ctx.enqueue_create_buffer[DType.float32](self.NX)
        self.x16 = ctx.enqueue_create_buffer[DType.bfloat16](self.NX)
        self.xt16 = ctx.enqueue_create_buffer[DType.bfloat16](self.NX)
        self.act = ctx.enqueue_create_buffer[DType.float32](L * self.lact())
        self.scr = ctx.enqueue_create_buffer[DType.float32](2 * SR * self.er() + 2 * SR * EP + ceildiv(SR, XRCH) * DM * EP + self.er() * max(DM, FF))
        ctx.enqueue_memset(self.xg, 0)
        ctx.enqueue_memset(self.xm, 0)
        ctx.enqueue_memset(self.xv, 0)
        ctx.enqueue_memset(self.act, 0)
        ctx.enqueue_memset(self.scr, 0)
        var h = List[Float32](length=self.NX, fill=0)
        var rng = XRng(seed)
        for l in range(L):
            if self.routed():
                for j in range(DM * EP):
                    h[self.rofs(l) + j] = Float32(0.02 * rng.normal()) if j % EP < self.nopt else 0
            for t in range(4):
                if not self.has(t):
                    continue
                var bd = 1 / sqrt(Float64(self.tin(t)))
                for j in range(self.er() * self.tin(t)):
                    h[self.aofs(l, t) + j] = Float32(bd * (2 * rng.unif() - 1))
                if bstd > 0:
                    for j in range(self.er() * self.tout(t)):
                        h[self.bofs(l, t) + j] = Float32(bstd * rng.normal())
        self.upload(ctx, h)

    def upload(self, ctx: DeviceContext, h: List[Float32]) raises:
        ctx.enqueue_copy(dst_buf=self.xb, src_ptr=h.unsafe_ptr())
        ctx.enqueue_function[cast16_k](self.p(), H16(unsafe_from_address=Int(self.x16.unsafe_ptr())), Int32(self.NX), grid_dim=grid(self.NX), block_dim=THREADS)
        ctx.synchronize()

    def download(self, ctx: DeviceContext, buf: DeviceBuffer[DType.float32]) raises -> List[Float32]:
        var h = List[Float32](length=self.NX, fill=0)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=buf)
        ctx.synchronize()
        return h^

    def refresh(self, ctx: DeviceContext) raises:
        """bf16 transposes of every AT (-> A [in, E r]) and B (-> B^T [out, E r]) from the bf16 copy."""
        var w = H16(unsafe_from_address=Int(self.x16.unsafe_ptr()))
        var y = H16(unsafe_from_address=Int(self.xt16.unsafe_ptr()))
        var er = self.er()
        for l in range(self.L):
            for t in range(4):
                if not self.has(t):
                    continue
                var a = self.aofs(l, t)
                var b = self.bofs(l, t)
                ctx.enqueue_function[tr16h_k](w.unsafe_offset(a), y.unsafe_offset(a), Int32(er), Int32(self.tin(t)), grid_dim=(ceildiv(self.tin(t), TT), ceildiv(er, TT)), block_dim=(TT, 8))
                ctx.enqueue_function[tr16h_k](w.unsafe_offset(b), y.unsafe_offset(b), Int32(er), Int32(self.tout(t)), grid_dim=(ceildiv(self.tout(t), TT), ceildiv(er, TT)), block_dim=(TT, 8))

    def fold(self, ctx: DeviceContext, mut base: List[Float32], layer0: Int, layer_size: Int, toffs: List[Int]) raises:
        """Router-free merge: W += s AT^T B per target, fp64 sums (toffs[t] = W's offset inside a layer, W [in, out])."""
        if self.routed():
            raise Error("FAIL merge: a routed expert is input-dependent and does not fold into W; export the experts and the router instead")
        var h = self.download(ctx, self.xb)
        var er = self.er()
        var acc = List[Float64]()
        for l in range(self.L):
            for t in range(4):
                if not self.has(t):
                    continue
                var ni = self.tin(t)
                var no = self.tout(t)
                var a = self.aofs(l, t)
                var b = self.bofs(l, t)
                var w = layer0 + l * layer_size + toffs[t]
                acc = List[Float64](length=no, fill=0)
                for i in range(ni):
                    for o in range(no):
                        acc[o] = 0
                    for j in range(er):
                        var av = Float64(h[a + j * ni + i])
                        if av == 0:
                            continue
                        for o in range(no):
                            acc[o] += av * Float64(h[b + j * no + o])
                    for o in range(no):
                        base[w + i * no + o] = Float32(Float64(base[w + i * no + o]) + Float64(self.s) * acc[o])

    def route_stats(self, ctx: DeviceContext, n: Int) raises -> String:
        """Per layer and option: mean gate and the share of rows where it is the largest (n rows of the last forward)."""
        var out = String()
        var h = List[Float32](length=n * EP, fill=0)
        for l in range(self.L):
            ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=DeviceBuffer[DType.float32](ctx, self.gates(l), n * EP, owning=False))
            ctx.synchronize()
            var mean = List[Float64](length=EP, fill=0)
            var top = List[Int](length=EP, fill=0)
            for i in range(n):
                var b = 0
                for e in range(self.nopt):
                    mean[e] += Float64(h[i * EP + e])
                    if h[i * EP + e] > h[i * EP + b]:
                        b = e
                top[b] += 1
            out += " L" + String(l)
            for e in range(self.nopt):
                var nm = String("base") if e < self.null else "x" + String(e - self.null)
                out += " " + nm + " " + String(Float64(Int(mean[e] / Float64(n) * 1000 + 0.5)) / 1000) + "/" + String(Float64(Int(Float64(top[e]) / Float64(n) * 1000 + 0.5)) / 1000)
        return out
