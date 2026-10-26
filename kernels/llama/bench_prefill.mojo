# prefill timing: 511 tokens (bucket 512) three times; usage: bench_prefill MODEL.gguf (build -D WMMA_TB=1 -D WMMA_C_F16=0)
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from attn import KVT, KVPAGE, KVHSTR
from model import N_LAYERS, NKVH
from weights import Weights
from prefill import prefill
from std.sys import argv
from std.time import perf_counter_ns

def main() raises:
    var ctx = DeviceContext()
    var w = Weights(ctx, String(argv()[1]))
    comptime PAGES = 4
    comptime NKVE = PAGES * N_LAYERS * NKVH * KVHSTR
    var kc = ctx.enqueue_create_buffer[KVT](NKVE)
    var vc = ctx.enqueue_create_buffer[KVT](NKVE)
    var tab = ctx.enqueue_create_buffer[DType.int32](PAGES)
    with tab.map_to_host() as h:
        for p in range(PAGES):
            h[p] = Int32(p)
    var toks = List[Int]()
    for i in range(511):
        toks.append(1000 + i * 7)
    var Kc = TileTensor(kc, row_major[NKVE]())
    var Vc = TileTensor(vc, row_major[NKVE]())
    for r in range(3):
        var t0 = perf_counter_ns()
        prefill[512](ctx, w, toks, Kc, Vc, Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(tab.unsafe_ptr())), Float32(1e-5))
        print("prefill 511 tokens ms", Float64(perf_counter_ns() - t0) / 1e6)
