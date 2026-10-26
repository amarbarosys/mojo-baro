# Batched prefill helpers for serve/spark.mojo (wavegroup's T-row forward): weights are dequantised into an f16
# scratch and multiplied by f16 rows with the WMMA GEMM; these kernels are the glue around that GEMM.
from std.math import fma, tanh
from bexp import exp
from max.gpu import global_idx
from gemv_kq import kq_lane16, kq_bytes
from q4x_kernels import UP

comptime f32 = DType.float32
comptime f16 = DType.float16
comptime P32 = Pointer[Float32, MutAnyOrigin]
comptime P16 = Pointer[Float16, MutAnyOrigin]


def pf_dequant_kq[GT: Int](w: UP, o: P16, n32: Int32, k32: Int32):
    """n rows of a Q4_K / Q6_K matrix to f16 [n, k], with the GEMV's own unpack."""
    var t = Int(global_idx.x)
    var sbr = Int(k32) // 256
    if t < Int(n32) * sbr * 16:
        var sb = t // 16
        var r = kq_lane16[GT](w, sb * kq_bytes[GT](), t % 16)
        var v = fma(r[0].cast[f32](), SIMD[f32, 16](r[1]), SIMD[f32, 16](-r[2]))
        var at = (sb // sbr) * Int(k32) + (sb % sbr) * 256 + r[3]
        comptime for i in range(16):
            o[at + i] = v[i].cast[f16]()


def pf_dequant_q8(q: Pointer[Int8, MutAnyOrigin], s: P16, o: P16, nk: Int32):
    """The pack's q8 matrix (int8 [n*k], then one f16 scale per 32 along k) to f16."""
    var i = Int(global_idx.x)
    if i < Int(nk):
        o[i] = (Float32(q[i]) * s[i // 32].cast[f32]()).cast[f16]()


def pf_cast16[DT: DType](x: Pointer[Scalar[DT], MutAnyOrigin], o: P16, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        o[i] = x[i].cast[f16]()


def pf_qkv_split[BIAS: Bool](t: P32, bias: P32, q: P32, k: P32, v: P32, qd: Int32, kvd: Int32, n: Int32):
    """GEMM rows [T, qd + 2 kvd] (+ bias) into Q [T, qd], K [T, kvd], V [T, kvd]: the per-row layouts the kernels index."""
    var i = Int(global_idx.x)
    var w = Int(qd) + 2 * Int(kvd)
    if i >= Int(n) * w:
        return
    var r = i // w
    var c = i % w
    var x = t[i]
    comptime if BIAS:
        x += bias[c]
    if c < Int(qd):
        q[r * Int(qd) + c] = x
    elif c < Int(qd) + Int(kvd):
        k[r * Int(kvd) + c - Int(qd)] = x
    else:
        v[r * Int(kvd) + c - Int(qd) - Int(kvd)] = x


def pf_add(t: P32, x: P32, n: Int32):
    """Residual: x += t."""
    var i = Int(global_idx.x)
    if i < Int(n):
        x[i] += t[i]


def pf_act_mul[GELU: Bool, DT: DType](g: P32, u: P32, o: Pointer[Scalar[DT], MutAnyOrigin], n: Int32):
    """o = act(g) * u, cast to the activation type: the gate/up epilogue of the GEMV path."""
    var i = Int(global_idx.x)
    if i < Int(n):
        var a = g[i]
        comptime if GELU:
            a = 0.5 * a * (1 + tanh(0.7978845608028654 * a * (1 + 0.044715 * a * a)))
        else:
            a = a / (1 + exp(-a))
        o[i] = (a * u[i]).cast[DT]()
