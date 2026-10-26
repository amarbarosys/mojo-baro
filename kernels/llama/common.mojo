# Shared by decode and prefill: tensor views over raw addresses, the rms norm, the q6_K embedding rows.
from max.gpu import global_idx, block_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, TensorLayout, row_major
from elementwise import amar_rmsnorm_cast, EW_THREADS
from moe import q6k_value, Q6K_BYTES
from q4x_kernels import UP
from weights import Weights
from model import H

def tv[dt: DType, L: TensorLayout](ctx: DeviceContext, addr: Int, l: L) -> TileTensor[dt, L, MutAnyOrigin]:
    var b = DeviceBuffer[dt](ctx, Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=addr), l.size(), owning=False)
    return rebind[TileTensor[dt, L, MutAnyOrigin]](TileTensor(b, l))

def norm[ODT: DType, XL: TensorLayout, OL: TensorLayout](ctx: DeviceContext, w: Weights, name: String, X: TileTensor[DType.float32, XL, MutAnyOrigin],
        O: TileTensor[ODT, OL, MutAnyOrigin], eps: Float32, rows: Int) raises:
    var G = tv[DType.float32](ctx, w.addr(name), row_major[H]())
    ctx.enqueue_function[amar_rmsnorm_cast[XL, type_of(G).LayoutType, OL, ODT]](X, G, O, Int32(H), eps, grid_dim=rows, block_dim=EW_THREADS)

def embed_rows(w: UP, o: Pointer[Float32, MutAnyOrigin], toks: Pointer[Int32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    var r = Int(block_idx.y)
    o[r * H + i] = q6k_value(w, Int(toks[r]) * (H // 256) * Q6K_BYTES, i)
