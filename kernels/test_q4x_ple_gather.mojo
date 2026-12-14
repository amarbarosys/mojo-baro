"""amar_q4x_ple_gather vs the host ple_rows math (serve/q4x.mojo).

Gate: bf16 outputs within one bf16 ulp (8e-3 relative to the largest
magnitude, the test_q4x_hostops bf16 gate) of the host oracle for all three
table types ple_rows branches on (bf16 GT=30, Q5_0 GT=6, IQ4_NL GT=21).
With --fp-mode contract=off the outputs are expected bit-identical; the
exact-bit mismatch count is printed either way. Inputs are seeded LCG
bytes; PD=128 is the 35B per-layer-embedding row width.

Build (sm86, RTX A4000):
  ./.venv/bin/mojo build kernels/test_q4x_ple_gather.mojo -I kernels \
    --target-accelerator sm_86 --fp-mode contract=off \
    -o .work/test_q4x_ple_gather-sm86
Run:
  BARO_CUDART_LIB=/opt/cuda/lib64/libcudart.so \
  BARO_CUBLAS_LIB=/opt/cuda/lib64/libcublas.so \
  ./.work/test_q4x_ple_gather-sm86
(The library paths are this box's; verify with ldconfig -p on other hosts.)
"""

from std.memory import bitcast
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from q4x_ple_gather import amar_q4x_ple_gather

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime u8 = DType.uint8
comptime u16 = DType.uint16
comptime i32 = DType.int32
comptime PD = 128
comptime NH = 16
comptime T = 2
comptime NROWS = 64
comptime NT = 256


def lcg_next(mut s: UInt32) -> UInt8:
    s = s * 1664525 + 1013904223
    return UInt8((s >> 24) & 0xFF)


def f16_bytes(w: List[UInt8], off: Int) -> Float32:
    var u = UInt16(w[off]) | (UInt16(w[off + 1]) << 8)
    return bitcast[DType.float16, 1](SIMD[u16, 1](u))[0].cast[f32]()


def oracle[GT: Int](w: List[UInt8], rows: List[Int32], rb: Int) -> List[Float32]:
    # The ple_rows branches of serve/q4x.mojo, verbatim math, per element.
    var kv = SIMD[DType.int8, 16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    var out = List[Float32](capacity=T * NH * PD)
    for t in range(T):
        for hi in range(NH):
            var base0 = Int(rows[t * NH + hi]) * rb
            for j in range(PD):
                var v: Float32 = 0
                comptime if GT == 30:
                    var u = UInt16(w[base0 + 2 * j]) | (UInt16(w[base0 + 2 * j + 1]) << 8)
                    v = bitcast[bf16, 1](SIMD[u16, 1](u))[0].cast[f32]()
                elif GT == 6:
                    var b = j // 32
                    var jj = j % 32
                    var base = base0 + b * 22
                    var dh = f16_bytes(w, base)
                    var qh = UInt32(w[base + 2]) | (UInt32(w[base + 3]) << 8) | (UInt32(w[base + 4]) << 16) | (UInt32(w[base + 5]) << 24)
                    var q = Int(w[base + 6 + jj % 16])
                    var x = (q & 15) + (Int((qh >> UInt32(jj)) & 1) << 4) if jj < 16 else (q >> 4) + (Int((qh >> UInt32(jj)) & 1) << 4)
                    v = dh * Float32(x - 16)
                else:
                    var b = j // 32
                    var jj = j % 32
                    var base = base0 + b * 18
                    var dh = f16_bytes(w, base)
                    var q = Int(w[base + 2 + jj % 16])
                    var nib = (q & 15) if jj < 16 else (q >> 4)
                    v = dh * Float32(kv[nib])
                out.append(v)
    return out^


def run_gt[GT: Int](mut ctx: DeviceContext, label: String) raises:
    var rb = 2 * PD if GT == 30 else ((PD // 32) * 22 if GT == 6 else (PD // 32) * 18)
    var wtab = List[UInt8](capacity=NROWS * rb)
    var s = UInt32(20261214 + UInt32(GT))
    for _ in range(NROWS * rb):
        wtab.append(lcg_next(s))
    comptime if GT != 30:
        # LCG bytes make inf/nan f16 scales; real Q5_0/IQ4_NL scales are finite.
        # Force exponent 15 (2^0 range), keep sign and mantissa bits.
        var blk = rb // (PD // 32)
        for b in range(NROWS * (PD // 32)):
            var off = b * blk + 1
            wtab[off] = (wtab[off] & UInt8(0x83)) | UInt8(0x3C)
    var rows = List[Int32](capacity=T * NH)
    for _ in range(T * NH):
        rows.append(Int32((Int(lcg_next(s)) * 7 + 3) % NROWS))
    var want = oracle[GT](wtab, rows, rb)

    var w_h = ctx.enqueue_create_host_buffer[u8](NROWS * rb)
    for i in range(NROWS * rb):
        w_h[i] = wtab[i]
    var w_d = ctx.enqueue_create_buffer[u8](NROWS * rb)
    var rows_h = ctx.enqueue_create_host_buffer[i32](T * NH)
    for i in range(T * NH):
        rows_h[i] = rows[i]
    var rows_d = ctx.enqueue_create_buffer[i32](T * NH)
    var out_d = ctx.enqueue_create_buffer[bf16](T * NH * PD)
    var out_h = ctx.enqueue_create_host_buffer[bf16](T * NH * PD)
    ctx.enqueue_copy(dst_buf=w_d, src_buf=w_h)
    ctx.enqueue_copy(dst_buf=rows_d, src_buf=rows_h)
    ctx.synchronize()
    ctx.enqueue_function[amar_q4x_ple_gather[GT]](
        w_d.unsafe_ptr(), rows_d.unsafe_ptr(), out_d.unsafe_ptr(),
        Int32(rb), Int32(PD), Int32(NH), grid_dim=(NH, T), block_dim=NT,
    )
    ctx.enqueue_copy(dst_buf=out_h, src_buf=out_d)
    ctx.synchronize()

    var maxmag = Float32(0)
    for v in want:
        if abs(v) > maxmag:
            maxmag = abs(v)
    var bad = 0
    var exact_bad = 0
    var maxdiff = Float64(0)
    for i in range(T * NH * PD):
        var got = out_h[i].cast[f32]()
        var d = abs(Float64(got) - Float64(want[i].cast[bf16]().cast[f32]()))
        if d > maxdiff:
            maxdiff = d
        if d > Float64(maxmag) * 8e-3:
            bad += 1
        if bitcast[u16, 1](SIMD[bf16, 1](out_h[i]))[0] != bitcast[u16, 1](SIMD[bf16, 1](want[i].cast[bf16]()))[0]:
            exact_bad += 1
    if bad:
        raise Error("FAIL ple_gather GT=" + label + ": " + String(bad) + " outputs past one bf16 ulp, maxdiff " + String(maxdiff))
    print("PASS ple_gather GT=", label, "bit-exact", T * NH * PD - exact_bad, "/", T * NH * PD)

    # Informational launch timing only (a bench win wires nothing, docs/rules.md).
    var reps = 200
    var t0 = perf_counter_ns()
    for _ in range(reps):
        ctx.enqueue_function[amar_q4x_ple_gather[GT]](
            w_d.unsafe_ptr(), rows_d.unsafe_ptr(), out_d.unsafe_ptr(),
            Int32(rb), Int32(PD), Int32(NH), grid_dim=(NH, T), block_dim=NT,
        )
    ctx.synchronize()
    var t1 = perf_counter_ns()
    print("  timing (info):", String(Float64(t1 - t0) / 1e6 / Float64(reps)), "ms/launch enqueue+exec")


def main() raises:
    var ctx = DeviceContext()
    run_gt[30](ctx, "30 bf16")
    run_gt[6](ctx, "6 Q5_0")
    run_gt[21](ctx, "21 IQ4_NL")
    print("PLE_GATHER OK (bf16, Q5_0, IQ4_NL vs ple_rows host math)")
