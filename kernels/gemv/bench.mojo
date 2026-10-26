# M2 gate: mojo-baro's k-quant GEMV (q4_K, f32 activations) at a decode shape, effective GB/s against 960.
# Weights rotate over >= 256 MB of copies so the 96 MB Infinity Cache cannot serve them (decode reads each layer once).
# -D GV_N/GV_K: output rows and reduction length (K multiple of 256). -D GV_GT: 12 q4_K, 14 q6_K.
from std.sys import get_defined_int
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from gemv_kq import amar_gemv_kq, kq_bytes
from matmul_skinny import ROW_WAVES, ROW_THREADS

comptime N = get_defined_int["GV_N", 2048]()
comptime K = get_defined_int["GV_K", 2048]()
comptime GT = get_defined_int["GV_GT", 12]()
comptime WB = N * (K // 256) * kq_bytes[GT]()
comptime COPIES = max(1, (256 << 20) // WB)

def main() raises:
    var ctx = DeviceContext()
    var w = ctx.enqueue_create_buffer[DType.uint8](WB * COPIES)
    var x = ctx.enqueue_create_buffer[DType.float32](K)
    var c = ctx.enqueue_create_buffer[DType.float32](N)
    var o = ctx.enqueue_create_buffer[DType.float32](N)
    w.enqueue_fill(0)
    x.enqueue_fill(1.0)
    c.enqueue_fill(0.0)
    var X = TileTensor(x, row_major[1, K]())
    var C = TileTensor(c, row_major[N]())
    var O = TileTensor(o, row_major[N]())
    comptime kern = amar_gemv_kq[GT, GT, 0, type_of(X).LayoutType, type_of(C).LayoutType, type_of(O).LayoutType, DType.float32]

    def launch(i: Int) raises {ctx, w, X, C, O}:
        ctx.enqueue_function[kern](X, w.unsafe_ptr() + (i % COPIES) * WB, C, O, Int32(N), Int32(K), Int32(N), Int32(0),
                                   grid_dim=(N + ROW_WAVES - 1) // ROW_WAVES, block_dim=ROW_THREADS)

    for i in range(2000): # clock ramp
        launch(i)
    ctx.synchronize()

    def timed() raises {launch}:
        for i in range(COPIES * 4):
            launch(i)

    var us = Float64(ctx.execution_time(timed, 1)) / 1e3 / Float64(COPIES * 4)
    print("n", N, "k", K, "gt", GT, "weight_bytes", WB, "us", us, "GB/s", Float64(WB) / us / 1e3, "of 960:", Float64(WB) / us / 1e3 / 960)
