# Llama rope as llama.cpp runs a GGUF (rope type NORM): rotate adjacent pairs (2i, 2i+1), theta = pos * base^(-2i/HD) / ff[i],
# ff = the GGUF tensor rope_freqs (Llama 3 long-context scaling). X is [T*NH, HD] f32, row r*NH+h at position pos0+r.
# grid (NH, T), block HD/2.
from max.gpu import block_idx, thread_idx
from layout import TileTensor, TensorLayout
from bexp import cos, sin, exp, log
from model import HD, FREQ_BASE

def wg_rope_norm[XL: TensorLayout, FL: TensorLayout](
    X: TileTensor[DType.float32, XL, MutAnyOrigin], FF: TileTensor[DType.float32, FL, MutAnyOrigin], pos0: Int32, nh: Int32
):
    var i = Int(thread_idx.x)
    var r = Int(block_idx.y)
    var row = r * Int(nh) + Int(block_idx.x)
    var theta = Float32(Int(pos0) + r) * exp(Float32(-2 * i) / Float32(HD) * log(FREQ_BASE)) / rebind[Float32](FF[i])
    var c = cos(theta)
    var s = sin(theta)
    var x0 = rebind[Float32](X[row, 2 * i])
    var x1 = rebind[Float32](X[row, 2 * i + 1])
    X[row, 2 * i] = rebind[X.ElementType](x0 * c - x1 * s)
    X[row, 2 * i + 1] = rebind[X.ElementType](x0 * s + x1 * c)
