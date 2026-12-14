"""Q4_K coalesced repack parity: q4k_dot_blocks over a repacked buffer must
equal the non-coalesced reader over the original buffer, bit for bit.

Build twice and compare the DIGEST lines:
  mojo build kernels/test_q4x_coalesced_parity.mojo -I kernels -o /tmp/tqcp-off
  mojo build kernels/test_q4x_coalesced_parity.mojo -I kernels -D Q4X_GEMM_COALESCED=1 -o /tmp/tqcp-on
Off reads the original layout, on reads the repacked layout (test-local
copy of the serve/q4x.mojo repack algorithm). Identical DIGEST lines are
the gate. Also checks the n_bytes % 576 guard raises.
"""
from std.sys import exit, get_defined_int, has_accelerator
from std.memory import bitcast
from max.gpu import WARP_SIZE, lane_id
from max.gpu.host import DeviceContext
from layout import TileTensor, TensorLayout, row_major
from moe import q4k_dot_blocks

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime u8 = DType.uint8
comptime COALESCED = get_defined_int["Q4X_GEMM_COALESCED", 0]() != 0
comptime MAXK = 16384


def gemv[XL: TensorLayout](X: TileTensor[bf16, XL, MutAnyOrigin], w: MutPointer[Scalar[u8], MutAnyOrigin], y: MutPointer[Scalar[f32], MutAnyOrigin], nb: Int32):
    if lane_id() == 0:
        y[0] = q4k_dot_blocks(X, w, 0, 0, Int(nb) * 256)


def repack_coalesced(src: List[UInt8]) raises -> List[UInt8]:
    var grp_bytes = 4 * 144
    if len(src) % grp_bytes != 0:
        raise Error("q4x: repack_q4k_coalesced_in_place: n_bytes not a multiple of grp_bytes: " + String(len(src)))
    var dst = List[UInt8](length=len(src), fill=0)
    var n_grp = len(src) // grp_bytes
    for g in range(n_grp):
        var base = g * grp_bytes
        for b in range(4):
            var src_off = base + b * 144
            for k in range(16):
                dst[base + b * 16 + k] = src[src_off + k]
            for k in range(128):
                dst[base + 64 + b * 128 + k] = src[src_off + 16 + k]
    return dst^


def fill_w(nb: Int, seed: UInt64) -> List[UInt8]:
    var out = List[UInt8](length=nb * 144, fill=0)
    var s = seed
    for b in range(nb):
        var base = b * 144
        out[base + 0] = 0x00
        out[base + 1] = 0x3C
        out[base + 2] = 0x00
        out[base + 3] = 0x38
        for k in range(4, 144):
            s = s * 6364136223846793005 + 1442695040888963407
            out[base + k] = UInt8((s >> 33) & 0xFF)
    return out^


def main() raises:
    if not has_accelerator():
        print("SKIP no accelerator")
        return
    var bad = 0
    var guarded = False
    try:
        _ = repack_coalesced(List[UInt8](length=575, fill=0))
    except:
        guarded = True
    print("PASS guard" if guarded else "FAIL guard: 575 did not raise")
    if not guarded:
        bad += 1
    var ctx = DeviceContext()
    var x = ctx.enqueue_create_buffer[bf16](MAXK)
    with x.map_to_host() as h:
        var s = UInt64(0x1234567)
        for i in range(MAXK):
            s = s * 6364136223846793005 + 1442695040888963407
            var v = Float32(Int((s >> 40) & 0x1FF) - 256) * 0.00390625
            h[i] = v.cast[bf16]()
    var X = TileTensor(x, row_major[1, MAXK]())
    var y = ctx.enqueue_create_buffer[f32](1)
    for idx in range(3):
        var nb = 4 if idx == 0 else (8 if idx == 1 else 64)
        var orig = fill_w(nb, 0x51F4A3B7 ^ UInt64(nb))
        var src = List[UInt8](length=len(orig), fill=0)
        for i in range(len(orig)):
            src[i] = orig[i]
        if COALESCED:
            src = repack_coalesced(src^)
        var w = ctx.enqueue_create_buffer[u8](len(src))
        with w.map_to_host() as h:
            for i in range(len(src)):
                h[i] = src[i]
        comptime G = gemv[type_of(X).LayoutType]
        ctx.enqueue_function[G](X, w.unsafe_ptr(), y.unsafe_ptr(), Int32(nb), grid_dim=1, block_dim=WARP_SIZE)
        ctx.synchronize()
        with y.map_to_host() as h:
            var bits = bitcast[DType.uint32, 1](SIMD[f32, 1](h[0]))[0]
            print("DIGEST nb=", nb, "coalesced=", COALESCED, "bits=", hex(Int(bits)))
    if bad:
        exit(1)
    print("PASS parity-run (compare DIGEST bits off vs on)")
