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

    def __init__(out self, ctx: DeviceContext, ns: Int, lpd: Int = 1) raises:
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
        self.oc = ctx.enqueue_create_buffer[DType.bfloat16](L * (4 * DD + 3 * DF) if lpd > 1 else 1)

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

    def one[exact: Bool](self, ctx: DeviceContext, m: Model[exact], p: F, w: F, g: F, mom: F, sc: F, w16: H16, rows: Int, cols: Int,
                         lr: Float32, wd: Float32, beta: Float32, slot: Int, fresh: Bool) raises:
        var o = (Int(w) - Int(p)) // 4
        var n = rows * cols
        ctx.enqueue_function[mu_nest_k](g.unsafe_offset(o), mom.unsafe_offset(o), sc, self.fp(self.u), Int32(n), beta, grid_dim=grid(n), block_dim=THREADS)
        var xo: H16
        if self.lpd > 1:  # Lazy Polar Drift: NS only on refresh steps, the cached factor between them
            var c = self.hp(self.oc).unsafe_offset(slot)
            if fresh:
                ctx.enqueue_function[cp16_k](self.orth(ctx, m, rows, cols), c, Int32(n), grid_dim=grid(n), block_dim=THREADS)
            xo = c
        else:
            xo = self.orth(ctx, m, rows, cols)
        var s = Float32(0.2 * sqrt(Float64(max(rows, cols))))
        ctx.enqueue_function[mu_apply_k](w, xo, w16.unsafe_offset(o), Int32(n), lr, wd, s, grid_dim=grid(n), block_dim=THREADS)

    def step[exact: Bool](self, ctx: DeviceContext, m: Model[exact], p: F, g: F, mom: F, sc: F, w16: H16, lr: Float32, wd: Float32, beta: Float32, it: Int = 0) raises:
        """Muon update of every layer's 7 matrices (the AdamW ranges are the caller's)."""
        var fresh = self.lpd <= 1 or it % self.lpd == 0
        for l in range(L):
            var w = layer(p, l)
            var o = l * (4 * DD + 3 * DF)
            self.one(ctx, m, p, w.wq, g, mom, sc, w16, D, D, lr, wd, beta, o, fresh)
            self.one(ctx, m, p, w.wk, g, mom, sc, w16, D, D, lr, wd, beta, o + DD, fresh)
            self.one(ctx, m, p, w.wv, g, mom, sc, w16, D, D, lr, wd, beta, o + 2 * DD, fresh)
            self.one(ctx, m, p, w.wo, g, mom, sc, w16, D, D, lr, wd, beta, o + 3 * DD, fresh)
            self.one(ctx, m, p, w.w1, g, mom, sc, w16, FF, D, lr, wd, beta, o + 4 * DD, fresh)
            self.one(ctx, m, p, w.w3, g, mom, sc, w16, FF, D, lr, wd, beta, o + 4 * DD + DF, fresh)
            self.one(ctx, m, p, w.w2, g, mom, sc, w16, D, FF, lr, wd, beta, o + 4 * DD + 2 * DF, fresh)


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
    print("MUTEST PASS")
