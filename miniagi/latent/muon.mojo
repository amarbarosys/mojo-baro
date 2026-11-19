"""Muon for the 2-D weights (wq wk wv wo w1 w3 w2 of every layer): Nesterov momentum, Frobenius-normalise, 5 quintic
Newton-Schulz steps in bf16 on the linalg GEMMs, update scaled 0.2 sqrt(max(r, c)) so its RMS matches AdamW's and
lr carries over. Embedding, gains and the head stay on AdamW (run.mojo calls adamw16_k on those ranges only).
The momentum lives in AdamW's m buffer at the same offsets; v is unused there."""
from std.math import sqrt, ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from ops import F, THREADS, grid
from lmodel import *
from lops import CH, sumsq_k, clip_k, cast16_k, tr16t_k, tr16h_k, H16

comptime NA: Float32 = 3.4445
comptime NB: Float32 = -4.7750
comptime NC: Float32 = 2.0315


def mu_nest_k(g: F, mom: F, sc: F, u: F, n32: Int32, beta: Float32):
    var i = global_idx.x
    if i >= Int(n32):
        return
    var gi = g[unsafe_offset=i] * sc[unsafe_offset=1]
    var mi = beta * mom[unsafe_offset=i] + gi
    mom[unsafe_offset=i] = mi
    u[unsafe_offset=i] = gi + beta * mi


def mu_scale_k(u: F, nrm: F, n32: Int32):
    var i = global_idx.x
    if i < Int(n32):
        u[unsafe_offset=i] = u[unsafe_offset=i] / (nrm[unsafe_offset=0] + 1e-7)


def ns_b_k(a: F, aa: F, b16: H16, n32: Int32):
    var i = global_idx.x
    if i < Int(n32):
        b16[unsafe_offset=i] = (NB * a[unsafe_offset=i] + NC * aa[unsafe_offset=i]).cast[DType.bfloat16]()


def ns_ax_k(x16: H16, xf: F, n32: Int32):
    var i = global_idx.x
    if i < Int(n32):
        xf[unsafe_offset=i] = NA * x16[unsafe_offset=i].cast[DType.float32]()


def cp16_k(x: H16, y: H16, n32: Int32):
    var i = global_idx.x
    if i < Int(n32):
        y[unsafe_offset=i] = x[unsafe_offset=i]


def ns_m_k(ak: F, aak: F, m16: H16, r32: Int32):
    """M = NA I + NB A_k + NC A_k^2 (r x r): one quintic NS step as a left factor."""
    var i = global_idx.x
    var r = Int(r32)
    if i >= r * r:
        return
    var v = NB * ak[unsafe_offset=i] + NC * aak[unsafe_offset=i]
    if i // r == i % r:
        v += NA
    m16[unsafe_offset=i] = v.cast[DType.bfloat16]()


def mu_applyf_k(p: F, x: F, w16: H16, n32: Int32, lr: Float32, wd: Float32, s: Float32):
    var i = global_idx.x
    if i >= Int(n32):
        return
    var pn = p[unsafe_offset=i] * (1 - lr * wd) - lr * s * x[unsafe_offset=i]
    p[unsafe_offset=i] = pn
    w16[unsafe_offset=i] = pn.cast[DType.bfloat16]()


def eyeb_k(a: F, y16: H16, z16: H16, r32: Int32, eps: Float32, inv: Float32):
    """Y0 = (A + eps I) inv, Z0 = I (coupled NS for (A + eps I)^-1/2)."""
    var i = global_idx.x
    var r = Int(r32)
    if i >= r * r:
        return
    var d = i // r == i % r
    y16[unsafe_offset=i] = ((a[unsafe_offset=i] + (eps if d else 0)) * inv).cast[DType.bfloat16]()
    z16[unsafe_offset=i] = Float32(1 if d else 0).cast[DType.bfloat16]()


def ns_t_k(zy: F, t16: H16, r32: Int32):
    """T = (3 I - Z Y) / 2."""
    var i = global_idx.x
    var r = Int(r32)
    if i >= r * r:
        return
    t16[unsafe_offset=i] = (0.5 * (Float32(3 if i // r == i % r else 0) - zy[unsafe_offset=i])).cast[DType.bfloat16]()


def sc16_k(x: H16, y: H16, n32: Int32, s: Float32):
    var i = global_idx.x
    if i < Int(n32):
        y[unsafe_offset=i] = (x[unsafe_offset=i].cast[DType.float32]() * s).cast[DType.bfloat16]()


def graft_k(u: F, g: F, v: F, sc: F, d: F, n32: Int32, b2: Float32, c2: Float32):
    """v <- b2 v + (1 - b2) g^2 (g clipped), d = u / (sqrt(v c2) + 1e-8): the RMSprop step whose norm the update inherits."""
    var i = global_idx.x
    if i >= Int(n32):
        return
    var gi = g[unsafe_offset=i] * sc[unsafe_offset=1]
    var vi = b2 * v[unsafe_offset=i] + (1 - b2) * gi * gi
    v[unsafe_offset=i] = vi
    d[unsafe_offset=i] = u[unsafe_offset=i] / (sqrt(vi * c2) + 1e-8)


def mu_applyg_k(p: F, x: F, w16: H16, n32: Int32, lr: Float32, wd: Float32, gn: F, un: F):
    """p <- p (1 - lr wd) - lr (||d|| / ||U||) U: direction from the damped polar, length from the RMSprop step."""
    var i = global_idx.x
    if i >= Int(n32):
        return
    var pn = p[unsafe_offset=i] * (1 - lr * wd) - lr * gn[unsafe_offset=0] / (un[unsafe_offset=0] + 1e-12) * x[unsafe_offset=i]
    p[unsafe_offset=i] = pn
    w16[unsafe_offset=i] = pn.cast[DType.bfloat16]()


def mu_apply_k(p: F, x16: H16, w16: H16, n32: Int32, lr: Float32, wd: Float32, s: Float32):
    var i = global_idx.x
    if i >= Int(n32):
        return
    var pn = p[unsafe_offset=i] * (1 - lr * wd) - lr * s * x16[unsafe_offset=i].cast[DType.float32]()
    p[unsafe_offset=i] = pn
    w16[unsafe_offset=i] = pn.cast[DType.bfloat16]()


struct Muon:
    var u: DeviceBuffer[DType.float32]
    var xf: DeviceBuffer[DType.float32]
    var a: DeviceBuffer[DType.float32]
    var aa: DeviceBuffer[DType.float32]
    var x16: DeviceBuffer[DType.bfloat16]
    var xt16: DeviceBuffer[DType.bfloat16]
    var a16: DeviceBuffer[DType.bfloat16]
    var b16: DeviceBuffer[DType.bfloat16]
    var part: DeviceBuffer[DType.float32]
    var nrm: DeviceBuffer[DType.float32]
    var ns: Int
    var oc: DeviceBuffer[DType.bfloat16]  # Lazy Polar Drift: cached polar factor of every matrix (lpd > 1)
    var lpd: Int
    var leps: Float32  # v3 damping eps (2 NS steps ~ 7e-3, 3 ~ 6e-4)
    var vb: F  # v3: AdamW's v buffer (unused for Muon matrices), the graft's second moment
    var c2: Float32
    var b2: Float32
    var gt: DeviceBuffer[DType.float32]
    var gn: DeviceBuffer[DType.float32]
    var hyb: Bool  # wo and w2 stay on AdamW (zinit-friendly): Muon on q, k, v, w1, w3 only
    var ver: Int  # 1: cache the polar factor (LPD v1); 2: cache the NS polynomial P(X X^T) and apply it to fresh momentum (v2)
    var p16: DeviceBuffer[DType.bfloat16]
    var t16: DeviceBuffer[DType.bfloat16]

    def __init__(out self, ctx: DeviceContext, ns: Int, lpd: Int = 1, ver: Int = 1) raises:
        var r = min(D, FF)
        self.u = ctx.enqueue_create_buffer[DType.float32](DF)
        self.xf = ctx.enqueue_create_buffer[DType.float32](DF)
        self.a = ctx.enqueue_create_buffer[DType.float32](r * r)
        self.aa = ctx.enqueue_create_buffer[DType.float32](r * r)
        self.x16 = ctx.enqueue_create_buffer[DType.bfloat16](DF)
        self.xt16 = ctx.enqueue_create_buffer[DType.bfloat16](DF)
        self.a16 = ctx.enqueue_create_buffer[DType.bfloat16](r * r)
        self.b16 = ctx.enqueue_create_buffer[DType.bfloat16](r * r)
        self.part = ctx.enqueue_create_buffer[DType.float32](ceildiv(DF, CH))
        self.nrm = ctx.enqueue_create_buffer[DType.float32](2)
        self.ns = ns
        self.lpd = lpd
        self.ver = ver
        self.hyb = False
        self.leps = 7e-3
        self.c2 = 1
        self.b2 = 0.999
        self.gt = ctx.enqueue_create_buffer[DType.float32](DF if ver == 3 else 1)
        self.gn = ctx.enqueue_create_buffer[DType.float32](2)
        self.vb = F(unsafe_from_address=Int(self.gn.unsafe_ptr()))  # placeholder: run.mojo points it at AdamW's v
        self.oc = ctx.enqueue_create_buffer[DType.bfloat16]((L * 7 * r * r if ver >= 2 else L * (4 * DD + 3 * DF)) if (lpd > 1 or ver == 2) else 1)
        self.p16 = ctx.enqueue_create_buffer[DType.bfloat16](r * r)
        self.t16 = ctx.enqueue_create_buffer[DType.bfloat16](r * r)

    def fp(self, b: DeviceBuffer[DType.float32]) -> F:
        return F(unsafe_from_address=Int(b.unsafe_ptr()))

    def hp(self, b: DeviceBuffer[DType.bfloat16]) -> H16:
        return H16(unsafe_from_address=Int(b.unsafe_ptr()))

    def orth[exact: Bool](self, ctx: DeviceContext, m: Model[exact], rows: Int, cols: Int) raises -> H16:
        """x16 [rows, cols] = NS-orthogonalised u [rows, cols] (fp32, already in self.u). Works on the wide view
        (r <= c): a tall matrix is transposed in and out."""
        var n = rows * cols
        var tall = rows > cols
        var r = cols if tall else rows
        var c = rows if tall else cols
        var u = self.fp(self.u)
        var x16 = self.hp(self.x16)
        var xt16 = self.hp(self.xt16)
        ctx.enqueue_function[sumsq_k](u, self.fp(self.part), Int32(n), grid_dim=grid(ceildiv(n, CH)), block_dim=THREADS)
        ctx.enqueue_function[clip_k](self.fp(self.part), Int32(ceildiv(n, CH)), self.fp(self.nrm), Float32(1), grid_dim=1, block_dim=256)
        ctx.enqueue_function[mu_scale_k](u, self.fp(self.nrm), Int32(n), grid_dim=grid(n), block_dim=THREADS)
        if tall:
            ctx.enqueue_function[tr16t_k](u, x16, Int32(rows), Int32(cols), grid_dim=(ceildiv(cols, 32), ceildiv(rows, 32)), block_dim=(32, 8))
        else:
            ctx.enqueue_function[cast16_k](u, x16, Int32(n), grid_dim=grid(n), block_dim=THREADS)
        for _ in range(self.ns):
            m.lin(ctx, self.fp(self.a), x16, x16, r, r, c, False)
            ctx.enqueue_function[cast16_k](self.fp(self.a), self.hp(self.a16), Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
            m.lin(ctx, self.fp(self.aa), self.hp(self.a16), self.hp(self.a16), r, r, r, False)
            ctx.enqueue_function[ns_b_k](self.fp(self.a), self.fp(self.aa), self.hp(self.b16), Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
            ctx.enqueue_function[tr16h_k](x16, xt16, Int32(r), Int32(c), grid_dim=(ceildiv(c, 32), ceildiv(r, 32)), block_dim=(32, 8))
            ctx.enqueue_function[ns_ax_k](x16, self.fp(self.xf), Int32(n), grid_dim=grid(n), block_dim=THREADS)
            m.lin(ctx, self.fp(self.xf), self.hp(self.b16), xt16, r, c, r, True)
            ctx.enqueue_function[cast16_k](self.fp(self.xf), x16, Int32(n), grid_dim=grid(n), block_dim=THREADS)
        if tall:  # back to [rows, cols]
            ctx.enqueue_function[tr16h_k](x16, xt16, Int32(r), Int32(c), grid_dim=(ceildiv(c, 32), ceildiv(r, 32)), block_dim=(32, 8))
            return xt16
        return x16

    def poly[exact: Bool](self, ctx: DeviceContext, m: Model[exact], x16: H16, rows: Int, cols: Int, dst: H16) raises:
        """dst [r, r] = P with NS^ns(X) = P X (wide) or X P (tall), X = x16 [rows, cols] normalised, r = min dim.
        Every quintic step is a polynomial in A = X X^T (or X^T X), so P builds from r x r GEMMs only:
        A_k = P A P, M = a I + b A_k + c A_k^2, P <- M P (all symmetric, commuting)."""
        var r = min(rows, cols)
        var c = max(rows, cols)
        var a = self.fp(self.a)
        var tmp = self.fp(self.xf)
        var a16 = self.hp(self.a16)
        var m16 = self.hp(self.b16)
        var p16 = self.hp(self.p16)
        var t16 = self.hp(self.t16)
        if rows > cols:  # tall: A = X^T X by dwg (c += a^T b), no transpose
            ctx.enqueue_memset(DeviceBuffer[DType.float32](ctx, a, r * r, owning=False), 0)
            m.dwg[DType.bfloat16, DType.bfloat16](ctx, x16, x16, x16, x16, a, a, a, r, r, c, 1)
        else:
            m.lin(ctx, a, x16, x16, r, r, c, False)
        ctx.enqueue_function[cast16_k](a, a16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
        for k in range(self.ns):
            var ak16 = a16
            if k > 0:  # A_k = P A P
                m.lin(ctx, tmp, p16, a16, r, r, r, False)
                ctx.enqueue_function[cast16_k](tmp, t16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
                m.lin(ctx, self.fp(self.aa), t16, p16, r, r, r, False)
                ctx.enqueue_function[cast16_k](self.fp(self.aa), t16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
                ak16 = t16
            var akf = a if k == 0 else self.fp(self.aa)
            m.lin(ctx, tmp, ak16, ak16, r, r, r, False)  # A_k^2 (A_k symmetric)
            ctx.enqueue_function[ns_m_k](akf, tmp, m16, Int32(r), grid_dim=grid(r * r), block_dim=THREADS)
            if k == 0:
                ctx.enqueue_function[cp16_k](m16, p16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
            else:
                m.lin(ctx, tmp, m16, p16, r, r, r, False)
                ctx.enqueue_function[cast16_k](tmp, p16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
        ctx.enqueue_function[cp16_k](p16, dst, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)

    def dinv[exact: Bool](self, ctx: DeviceContext, m: Model[exact], x16: H16, rows: Int, cols: Int, dst: H16) raises:
        """dst = (A + eps I)^-1/2 (A = X X^T or X^T X of the normalised momentum, r x r) by coupled Newton-Schulz on
        Y0 = (A + eps I) / (1 + eps) (spectrum in (eps / (1 + eps), 1], cond ~ 1 / eps): Z -> Y0^-1/2, then / sqrt(1 + eps)."""
        var r = min(rows, cols)
        var c = max(rows, cols)
        var a = self.fp(self.a)
        var tmp = self.fp(self.xf)
        var y16 = self.hp(self.p16)
        var z16 = self.hp(self.a16)
        var t16 = self.hp(self.t16)
        var w16 = self.hp(self.b16)
        if rows > cols:
            ctx.enqueue_memset(DeviceBuffer[DType.float32](ctx, a, r * r, owning=False), 0)
            m.dwg[DType.bfloat16, DType.bfloat16](ctx, x16, x16, x16, x16, a, a, a, r, r, c, 1)
        else:
            m.lin(ctx, a, x16, x16, r, r, c, False)
        var s = 1 + self.leps
        ctx.enqueue_function[eyeb_k](a, y16, z16, Int32(r), self.leps, Float32(1 / s), grid_dim=grid(r * r), block_dim=THREADS)
        for _ in range(16):
            m.lin(ctx, tmp, z16, y16, r, r, r, False)  # Z Y (symmetric, commuting)
            ctx.enqueue_function[ns_t_k](tmp, t16, Int32(r), grid_dim=grid(r * r), block_dim=THREADS)
            m.lin(ctx, tmp, y16, t16, r, r, r, False)
            ctx.enqueue_function[cast16_k](tmp, w16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
            m.lin(ctx, self.fp(self.aa), t16, z16, r, r, r, False)
            ctx.enqueue_function[cast16_k](self.fp(self.aa), z16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
            ctx.enqueue_function[cp16_k](w16, y16, Int32(r * r), grid_dim=grid(r * r), block_dim=THREADS)
        ctx.enqueue_function[sc16_k](z16, dst, Int32(r * r), Float32(1 / sqrt(Float64(s))), grid_dim=grid(r * r), block_dim=THREADS)

    def papply[exact: Bool](self, ctx: DeviceContext, m: Model[exact], x16: H16, q16: H16, rows: Int, cols: Int) raises -> F:
        """U = P X (wide: dwg, P symmetric) or X P (tall: lin, X P^T = X P) into xf, original [rows, cols] layout."""
        var u = self.fp(self.xf)
        if rows > cols:
            m.lin(ctx, u, x16, q16, rows, cols, cols, False)
        else:
            ctx.enqueue_memset(DeviceBuffer[DType.float32](ctx, u, rows * cols, owning=False), 0)
            m.dwg[DType.bfloat16, DType.bfloat16](ctx, q16, x16, x16, x16, u, u, u, rows, cols, rows, 1)
        return u

    def norm16(self, ctx: DeviceContext, n: Int) raises:
        """u <- u / ||u||_F, x16 <- bf16(u) in the original layout."""
        var u = self.fp(self.u)
        ctx.enqueue_function[sumsq_k](u, self.fp(self.part), Int32(n), grid_dim=grid(ceildiv(n, CH)), block_dim=THREADS)
        ctx.enqueue_function[clip_k](self.fp(self.part), Int32(ceildiv(n, CH)), self.fp(self.nrm), Float32(1), grid_dim=1, block_dim=256)
        ctx.enqueue_function[mu_scale_k](u, self.fp(self.nrm), Int32(n), grid_dim=grid(n), block_dim=THREADS)
        ctx.enqueue_function[cast16_k](u, self.hp(self.x16), Int32(n), grid_dim=grid(n), block_dim=THREADS)

    def one[exact: Bool](self, ctx: DeviceContext, m: Model[exact], p: F, w: F, g: F, mom: F, sc: F, w16: H16, rows: Int, cols: Int,
                         lr: Float32, wd: Float32, beta: Float32, slot: Int, fresh: Bool) raises:
        var o = (Int(w) - Int(p)) // 4
        var n = rows * cols
        ctx.enqueue_function[mu_nest_k](g.unsafe_offset(o), mom.unsafe_offset(o), sc, self.fp(self.u), Int32(n), beta, grid_dim=grid(n), block_dim=THREADS)
        var s = Float32(0.2 * sqrt(Float64(max(rows, cols))))
        if self.ver == 3:  # LPD v3: damped polar on the momentum, lazy Q, RMSprop-grafted length
            ctx.enqueue_function[graft_k](self.fp(self.u), g.unsafe_offset(o), self.vb.unsafe_offset(o), sc, self.fp(self.gt), Int32(n), self.b2, self.c2,
                grid_dim=grid(n), block_dim=THREADS)
            ctx.enqueue_function[sumsq_k](self.fp(self.gt), self.fp(self.part), Int32(n), grid_dim=grid(ceildiv(n, CH)), block_dim=THREADS)
            ctx.enqueue_function[clip_k](self.fp(self.part), Int32(ceildiv(n, CH)), self.fp(self.gn), Float32(1), grid_dim=1, block_dim=256)
            self.norm16(ctx, n)
            var q3 = self.hp(self.oc).unsafe_offset(slot)
            if fresh:
                self.dinv(ctx, m, self.hp(self.x16), rows, cols, q3)
            var u3 = self.papply(ctx, m, self.hp(self.x16), q3, rows, cols)
            ctx.enqueue_function[sumsq_k](u3, self.fp(self.part), Int32(n), grid_dim=grid(ceildiv(n, CH)), block_dim=THREADS)
            ctx.enqueue_function[clip_k](self.fp(self.part), Int32(ceildiv(n, CH)), self.fp(self.nrm), Float32(1), grid_dim=1, block_dim=256)
            ctx.enqueue_function[mu_applyg_k](w, u3, w16.unsafe_offset(o), Int32(n), lr, wd, self.fp(self.gn), self.fp(self.nrm), grid_dim=grid(n), block_dim=THREADS)
            return
        if self.ver == 2:  # LPD v2: P from the r x r polynomial on refresh steps, applied to the fresh momentum every step
            self.norm16(ctx, n)
            var q = self.hp(self.oc).unsafe_offset(slot)
            if fresh:
                self.poly(ctx, m, self.hp(self.x16), rows, cols, q)
            var uo = self.papply(ctx, m, self.hp(self.x16), q, rows, cols)
            # a stale P amplifies directions that were small at refresh: renormalise U to an NS output's Frobenius
            # norm (singular values ~0.9, so ||O||_F ~ sqrt(0.8 r)); without it gnorm reached 1e17 at lpd=4
            ctx.enqueue_function[sumsq_k](uo, self.fp(self.part), Int32(n), grid_dim=grid(ceildiv(n, CH)), block_dim=THREADS)
            ctx.enqueue_function[clip_k](self.fp(self.part), Int32(ceildiv(n, CH)), self.fp(self.nrm), Float32(1), grid_dim=1, block_dim=256)
            ctx.enqueue_function[mu_scale_k](uo, self.fp(self.nrm), Int32(n), grid_dim=grid(n), block_dim=THREADS)
            var fs = Float32(sqrt(0.8 * Float64(min(rows, cols))))
            ctx.enqueue_function[mu_applyf_k](w, uo, w16.unsafe_offset(o), Int32(n), lr, wd, s * fs, grid_dim=grid(n), block_dim=THREADS)
            return
        var xo: H16
        if self.lpd > 1:  # Lazy Polar Drift: NS only on refresh steps, the cached factor between them
            var c = self.hp(self.oc).unsafe_offset(slot)
            if fresh:
                ctx.enqueue_function[cp16_k](self.orth(ctx, m, rows, cols), c, Int32(n), grid_dim=grid(n), block_dim=THREADS)
            xo = c
        else:
            xo = self.orth(ctx, m, rows, cols)
        ctx.enqueue_function[mu_apply_k](w, xo, w16.unsafe_offset(o), Int32(n), lr, wd, s, grid_dim=grid(n), block_dim=THREADS)

    def step[exact: Bool](self, ctx: DeviceContext, m: Model[exact], p: F, g: F, mom: F, sc: F, w16: H16, lr: Float32, wd: Float32, beta: Float32, it: Int = 0) raises:
        """Muon update of every layer's 7 matrices (the AdamW ranges are the caller's)."""
        var fresh = self.lpd <= 1 or it % self.lpd == 0
        for l in range(L):
            var w = layer(p, l)
            var rr = min(D, FF) * min(D, FF)
            var o = l * (4 * DD + 3 * DF)
            var so = List[Int]()  # cache slot of each matrix: v1 holds the factor (its full size), v2 the r x r polynomial
            if self.ver >= 2:
                for j in range(7):
                    so.append(l * 7 * rr + j * rr)
            else:
                so = [o, o + DD, o + 2 * DD, o + 3 * DD, o + 4 * DD, o + 4 * DD + DF, o + 4 * DD + 2 * DF]
            self.one(ctx, m, p, w.wq, g, mom, sc, w16, D, D, lr, wd, beta, so[0], fresh)
            self.one(ctx, m, p, w.wk, g, mom, sc, w16, D, D, lr, wd, beta, so[1], fresh)
            self.one(ctx, m, p, w.wv, g, mom, sc, w16, D, D, lr, wd, beta, so[2], fresh)
            if not self.hyb:
                self.one(ctx, m, p, w.wo, g, mom, sc, w16, D, D, lr, wd, beta, so[3], fresh)
            self.one(ctx, m, p, w.w1, g, mom, sc, w16, FF, D, lr, wd, beta, so[4], fresh)
            self.one(ctx, m, p, w.w3, g, mom, sc, w16, FF, D, lr, wd, beta, so[5], fresh)
            if not self.hyb:
                self.one(ctx, m, p, w.w2, g, mom, sc, w16, D, FF, lr, wd, beta, so[6], fresh)


def mu_selftest[exact: Bool](ctx: DeviceContext, m: Model[exact], mu: Muon) raises:
    """NS on a random [D, FF] and [FF, D] u: rows (wide view) of X must be near-orthonormal: diag of X X^T in
    [0.5, 1.5] (quintic NS converges to ~0.7..1.2), |off-diagonal| < 0.1. Prints MUTEST PASS or raises FAIL."""
    var n = DF
    var h = List[Float32](length=n, fill=0)
    var s: UInt64 = 12345
    for i in range(n):
        s = s * 6364136223846793005 + 1442695040888963407
        h[i] = Float32(Int((s >> 33) % 2000001) - 1000000) / 1e6
    for shape in range(2):
        var rows = D if shape == 0 else FF
        var cols = FF if shape == 0 else D
        ctx.enqueue_copy(dst_buf=mu.u, src_ptr=h.unsafe_ptr())
        var xo = mu.orth(ctx, m, rows, cols)
        var x = List[BFloat16](length=n, fill=0)
        ctx.enqueue_copy(dst_ptr=x.unsafe_ptr(), src_buf=DeviceBuffer[DType.bfloat16](ctx, xo, n, owning=False))
        ctx.synchronize()
        var r = min(rows, cols)
        var c = max(rows, cols)
        var dmin: Float64 = 9
        var dmax: Float64 = 0
        var off: Float64 = 0
        for i in range(0, r, r // 16):
            for j in range(0, r, r // 16):
                var t: Float64 = 0
                for k in range(c):  # wide-view row i = column i of a tall matrix
                    var a = x[i * c + k] if shape == 0 else x[k * r + i]
                    var b = x[j * c + k] if shape == 0 else x[k * r + j]
                    t += Float64(a.cast[DType.float32]()) * Float64(b.cast[DType.float32]())
                if i == j:
                    dmin = min(dmin, t)
                    dmax = max(dmax, t)
                else:
                    off = max(off, abs(t))
        print("MUTEST", rows, "x", cols, "diag", dmin, dmax, "max_off", off)
        if dmin < 0.5 or dmax > 1.5 or off > 0.1:
            raise Error("FAIL mutest: " + String(rows) + "x" + String(cols) + " not orthogonal")
    # LPD v2: the r x r polynomial applied to X must reproduce the NS output (bf16 accumulation: rel. Frobenius <= 0.05)
    var pq = ctx.enqueue_create_buffer[DType.bfloat16](D * D)
    for shape in range(2):
        var rows = D if shape == 0 else FF
        var cols = FF if shape == 0 else D
        ctx.enqueue_copy(dst_buf=mu.u, src_ptr=h.unsafe_ptr())
        var xo = mu.orth(ctx, m, rows, cols)
        var ns = List[BFloat16](length=n, fill=0)
        ctx.enqueue_copy(dst_ptr=ns.unsafe_ptr(), src_buf=DeviceBuffer[DType.bfloat16](ctx, xo, n, owning=False))
        ctx.enqueue_copy(dst_buf=mu.u, src_ptr=h.unsafe_ptr())
        mu.norm16(ctx, n)
        var q = H16(unsafe_from_address=Int(pq.unsafe_ptr()))
        mu.poly(ctx, m, mu.hp(mu.x16), rows, cols, q)
        var uo = mu.papply(ctx, m, mu.hp(mu.x16), q, rows, cols)
        var v2 = List[Float32](length=n, fill=0)
        ctx.enqueue_copy(dst_ptr=v2.unsafe_ptr(), src_buf=DeviceBuffer[DType.float32](ctx, uo, n, owning=False))
        ctx.synchronize()
        var num: Float64 = 0
        var den: Float64 = 0
        for i in range(n):
            var a = Float64(ns[i].cast[DType.float32]())
            num += (Float64(v2[i]) - a) ** 2
            den += a * a
        var rel = sqrt(num / den)
        print("MUTEST v2", rows, "x", cols, "rel_frob_vs_NS", rel)
        if rel > 0.05:
            raise Error("FAIL mutest v2: " + String(rows) + "x" + String(cols) + " P X differs from NS by " + String(rel))
    # LPD v3: Q = (A + eps I)^-1/2 must satisfy Q A Q = I - eps Q^2 (sampled 16 x 16 entries, max abs error <= 0.03)
    ctx.enqueue_copy(dst_buf=mu.u, src_ptr=h.unsafe_ptr())
    mu.norm16(ctx, n)
    var q3 = H16(unsafe_from_address=Int(pq.unsafe_ptr()))
    mu.dinv(ctx, m, mu.hp(mu.x16), D, FF, q3)
    var qh = List[BFloat16](length=D * D, fill=0)
    var ah = List[Float32](length=D * D, fill=0)
    ctx.enqueue_copy(dst_ptr=qh.unsafe_ptr(), src_buf=pq)
    ctx.enqueue_copy(dst_ptr=ah.unsafe_ptr(), src_buf=mu.a)
    ctx.synchronize()
    var qf = List[Float64](length=D * D, fill=0)
    for i in range(D * D):
        qf[i] = Float64(qh[i].cast[DType.float32]())
    var aq = List[Float64](length=D * D, fill=0)  # A Q, needed only on sampled columns
    var worst: Float64 = 0
    for jj in range(16):
        var j = jj * (D // 16)
        for k in range(D):
            var t: Float64 = 0
            for l in range(D):
                t += Float64(ah[k * D + l]) * qf[l * D + j]
            aq[k * D + j] = t
        for ii in range(16):
            var i = ii * (D // 16)
            var lhs: Float64 = 0
            var q2: Float64 = 0
            for k in range(D):
                lhs += qf[i * D + k] * aq[k * D + j]
                q2 += qf[i * D + k] * qf[k * D + j]
            var rhs = (1.0 if i == j else 0.0) - Float64(mu.leps) * q2
            worst = max(worst, abs(lhs - rhs))
    print("MUTEST v3 eps", mu.leps, "max |QAQ - (I - eps Q^2)|", worst)
    if worst > 0.03:
        raise Error("FAIL mutest v3: damped inverse sqrt off by " + String(worst))
    print("MUTEST PASS")
