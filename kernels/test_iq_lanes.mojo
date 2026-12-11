"""IQ lane decoders + iq_row embed kernels vs gguf-py dequant on real GSQ blocks.

Fixtures: .work/gsq-iq-xs-t2/iqtest/gt{16,17,18,21,22,30}.{bin,f32} (8 blocks / one BF16 row).
"""
from std.memory import bitcast
from max.gpu import block_idx, thread_idx, lane_id
from max.gpu.host import DeviceContext
from layout import TileTensor, TensorLayout, row_major
from moe import iq2xxs_lane, iq2xs_lane, iq3xxs_lane, iq3s_lane, iq2s_lane, q5k_lane, iq4xs_lane, iq1m_lane, q3k_lane, KLane
from q4x_kernels import amar_q4x_iq_row, amar_q4x_bf16_row, q4_0_half, q5_0_half, q8_0_half, bf16_rows_dot, UP, FP

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime u8 = DType.uint8
comptime i32 = DType.int32
comptime DIR = ".work/gsq-iq-xs-t2/iqtest/"


def lane_bytes[GT: Int]() -> Int:
    comptime if GT == 11:
        return 110
    elif GT == 13:
        return 176
    elif GT == 16:
        return 66
    elif GT == 17:
        return 74
    elif GT == 18:
        return 98
    elif GT == 21:
        return 110
    elif GT == 22:
        return 82
    elif GT == 23:
        return 136
    else:
        return 56


def lane_decode[GT: Int](w: UP, y: FP, nblk: Int32):
    var i = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if i >= Int(nblk) * 256:
        return
    var b = i // 256
    var rem = i % 256
    var s = rem // 32
    var half = (rem % 32) // 16
    var li = rem % 16
    var base = b * lane_bytes[GT]()
    var ln: KLane
    comptime if GT == 11:
        ln = q3k_lane(w, base, s)
    elif GT == 13:
        ln = q5k_lane(w, base, s)
    elif GT == 16:
        ln = iq2xxs_lane(w, base, s)
    elif GT == 17:
        ln = iq2xs_lane(w, base, s)
    elif GT == 18:
        ln = iq3xxs_lane(w, base, s)
    elif GT == 21:
        ln = iq3s_lane(w, base, s)
    elif GT == 22:
        ln = iq2s_lane(w, base, s)
    elif GT == 23:
        ln = iq4xs_lane(w, base, s)
    else:
        ln = iq1m_lane(w, base, s)
    var pos: Int
    var v: Float32
    if half == 0:
        pos = b * 256 + ln[6] + li
        v = ln[2] * Float32(Int(ln[0][li])) - ln[4]
    else:
        pos = b * 256 + ln[7] + li
        v = ln[3] * Float32(Int(ln[1][li])) - ln[5]
    y[unsafe_offset=pos] = v

def half_decode[GT: Int](w: UP, y: FP):
    var i = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if i >= 2048:
        return
    var b = i // 32
    var h = (i % 32) // 16
    var l = i % 16
    comptime if GT == 2:
        y[unsafe_offset=i] = q4_0_half(w, b * 18, h)[l]
    elif GT == 6:
        y[unsafe_offset=i] = q5_0_half(w, b * 22, h)[l]
    else:
        y[unsafe_offset=i] = q8_0_half(w, b * 34, h)[l]

def bf16dot_kernel[XL: TensorLayout](X: TileTensor[bf16, XL, MutAnyOrigin], w: UP, y: FP):
    var s = bf16_rows_dot[1](X, w, SIMD[i32, 1](0), 0, 2048)
    if lane_id() == 0:
        y[unsafe_offset=0] = s[0]

def load_bytes(name: String) raises -> List[UInt8]:
    with open(DIR + name, "r") as f:
        return f.read_bytes()


def report(tag: String, gt: Int, yhost: List[Float32], ebuf: List[UInt8], n: Int) -> Bool:
    var refp = ebuf.unsafe_ptr().unsafe_bitcast[Scalar[f32]]()
    var bad = 0
    var worst = Float32(0)
    var first = -1
    for i in range(n):
        var d = abs(yhost[i] - refp[unsafe_offset=i])
        if d > worst:
            worst = d
        if d > Float32(1e-6):
            if first < 0:
                first = i
            bad += 1
    print(tag, "gt", gt, "bad", bad, "of", n, "worst", worst, "first", first)
    return bad == 0


def check_lane[GT: Int](ctx: DeviceContext) raises -> Bool:
    var wb = load_bytes("gt" + String(GT) + ".bin")
    var eb = load_bytes("gt" + String(GT) + ".f32")
    var w = ctx.enqueue_create_buffer[u8](len(wb))
    var y = ctx.enqueue_create_buffer[f32](2048)
    with w.map_to_host() as h:
        for i in range(len(wb)):
            h[i] = wb[i]
    ctx.enqueue_function[lane_decode[GT]](w.unsafe_ptr(), y.unsafe_ptr(), Int32(8), grid_dim=(8,), block_dim=256)
    ctx.synchronize()
    var got = List[Float32]()
    with y.map_to_host() as h:
        for i in range(2048):
            got.append(h[i])
    return report("lane", GT, got, eb, 2048)


def check_iqrow[GT: Int](ctx: DeviceContext) raises -> Bool:
    var wb = load_bytes("gt" + String(GT) + ".bin")
    var eb = load_bytes("gt" + String(GT) + ".f32")
    var w = ctx.enqueue_create_buffer[u8](len(wb))
    var y = ctx.enqueue_create_buffer[f32](2048)
    var toks = ctx.enqueue_create_buffer[i32](1)
    with w.map_to_host() as h:
        for i in range(len(wb)):
            h[i] = wb[i]
    with toks.map_to_host() as h:
        h[0] = Int32(0)
    var bb = len(wb) // 8
    ctx.enqueue_function[amar_q4x_iq_row[GT]](w.unsafe_ptr(), y.unsafe_ptr(), Int32(2048), toks.unsafe_ptr(), Int32(bb), Int32(2048), grid_dim=(8, 1), block_dim=256)
    ctx.synchronize()
    var got = List[Float32]()
    with y.map_to_host() as h:
        for i in range(2048):
            got.append(h[i])
    return report("iq_row", GT, got, eb, 2048)


def check_bf16(ctx: DeviceContext) raises -> Bool:
    var wb = load_bytes("gt30.bin")
    var eb = load_bytes("gt30.f32")
    var w = ctx.enqueue_create_buffer[u8](len(wb))
    var y = ctx.enqueue_create_buffer[f32](2048)
    var toks = ctx.enqueue_create_buffer[i32](1)
    with w.map_to_host() as h:
        for i in range(len(wb)):
            h[i] = wb[i]
    with toks.map_to_host() as h:
        h[0] = Int32(0)
    ctx.enqueue_function[amar_q4x_bf16_row](w.unsafe_ptr(), y.unsafe_ptr(), Int32(2048), toks.unsafe_ptr(), Int32(4096), Int32(2048), grid_dim=(8, 1), block_dim=256)
    ctx.synchronize()
    var got = List[Float32]()
    with y.map_to_host() as h:
        for i in range(2048):
            got.append(h[i])
    return report("bf16_row", 30, got, eb, 2048)


def check_half[GT: Int](ctx: DeviceContext) raises -> Bool:
    var wb = load_bytes("gt" + String(GT) + ".bin")
    var eb = load_bytes("gt" + String(GT) + ".f32")
    var w = ctx.enqueue_create_buffer[u8](len(wb))
    var y = ctx.enqueue_create_buffer[f32](2048)
    with w.map_to_host() as h:
        for i in range(len(wb)):
            h[i] = wb[i]
    ctx.enqueue_function[half_decode[GT]](w.unsafe_ptr(), y.unsafe_ptr(), grid_dim=(8,), block_dim=256)
    ctx.synchronize()
    var got = List[Float32]()
    with y.map_to_host() as h:
        for i in range(2048):
            got.append(h[i])
    return report("half", GT, got, eb, 2048)

def check_bf16dot(ctx: DeviceContext) raises -> Bool:
    var wb = load_bytes("gt30dot.bin")
    var xb = load_bytes("gt30dotx.bin")
    var eb = load_bytes("gt30dot.f32")
    var w = ctx.enqueue_create_buffer[u8](len(wb))
    var x = ctx.enqueue_create_buffer[bf16](2048)
    var y = ctx.enqueue_create_buffer[f32](1)
    with w.map_to_host() as h:
        for i in range(len(wb)):
            h[i] = wb[i]
    with x.map_to_host() as h:
        var p = xb.unsafe_ptr().unsafe_bitcast[Scalar[bf16]]()
        for i in range(2048):
            h[i] = p[unsafe_offset=i]
    var X = TileTensor(x, row_major[1, 2048]())
    comptime G = bf16dot_kernel[type_of(X).LayoutType]
    ctx.enqueue_function[G](X, w.unsafe_ptr(), y.unsafe_ptr(), grid_dim=(1,), block_dim=32)
    ctx.synchronize()
    var refp = eb.unsafe_ptr().unsafe_bitcast[Scalar[f32]]()
    var got = Float32(0)
    var want = refp[unsafe_offset=0]
    with y.map_to_host() as h:
        got = h[0]
    var ok = abs(got - want) < Float32(1e-3)
    print("bf16dot gt30 got", got, "want", want, "ok", ok)
    return ok

def main() raises:
    var ctx = DeviceContext()
    var fails = 0
    if not check_lane[13](ctx):
        fails += 1
    if not check_lane[23](ctx):
        fails += 1
    if not check_lane[29](ctx):
        fails += 1
    if not check_lane[16](ctx):
        fails += 1
    if not check_lane[17](ctx):
        fails += 1
    if not check_lane[18](ctx):
        fails += 1
    if not check_lane[21](ctx):
        fails += 1
    if not check_lane[22](ctx):
        fails += 1
    if not check_iqrow[17](ctx):
        fails += 1
    if not check_iqrow[18](ctx):
        fails += 1
    if not check_iqrow[21](ctx):
        fails += 1
    if not check_iqrow[22](ctx):
        fails += 1
    if not check_bf16(ctx):
        fails += 1
    if not check_lane[11](ctx):
        fails += 1
    if not check_half[2](ctx):
        fails += 1
    if not check_half[6](ctx):
        fails += 1
    if not check_half[8](ctx):
        fails += 1
    if not check_bf16dot(ctx):
        fails += 1
    if fails != 0:
        raise Error("FAIL iq lanes: " + String(fails) + " decoders wrong")
    print("PASS iq lanes")
