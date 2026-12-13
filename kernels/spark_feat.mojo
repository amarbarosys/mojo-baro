from max.gpu import block_idx, lane_id, thread_idx, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from bexp import exp
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from attn import KVT, HD, NQH, NKVH, kv_tab_off
from spark_kernels import rope_plain_body, rope_kv_body

comptime f32 = DType.float32
comptime P32 = Pointer[Float32, MutAnyOrigin]
comptime LORA_BLOCK = 256
comptime LORA_WAVES = LORA_BLOCK // WARP_SIZE
comptime LORA_RMAX = 64
comptime SCORE_BLOCK = 256


def amar_rope_qkv_p[
    NROT_: Int, NAT: Int, QLayout: TensorLayout, CLayout: TensorLayout, NLayout: TensorLayout, HD_: Int = HD, NQH_: Int = NQH, NKVH_: Int = NKVH,
    NEOX: Bool = True, FF: Bool = False, YARN: Bool = False
](
    Q: TileTensor[f32, QLayout, MutAnyOrigin],
    Kc: TileTensor[KVT, CLayout, MutAnyOrigin],
    Vc: TileTensor[KVT, CLayout, MutAnyOrigin],
    K: TileTensor[f32, NLayout, MutAnyOrigin],
    V: TileTensor[f32, NLayout, MutAnyOrigin],
    tab: MutPointer[Scalar[DType.int32], MutAnyOrigin],
    pos: Int32,
    freq_base: Float32,
    att_i: Int32,
    ff: Pointer[Float32, MutAnyOrigin],
    poff: Int32,
):
    var b = Int(block_idx.x)
    var t = Int(thread_idx.x)
    if b < NQH_:
        if t < NROT_ // 2:
            rope_plain_body[NROT_, NEOX=NEOX, FF=FF, YARN=YARN](Q, pos, Int32(NQH_), freq_base, ff, b, 0, t, Int(poff))
        return
    var k = b - NQH_
    rope_kv_body[NROT_, NAT, HD_=HD_, NKVH_=NKVH_, NEOX=NEOX, FF=FF, YARN=YARN](Kc, Vc, K, V, tab, pos, freq_base, att_i, ff, k % NKVH_, k // NKVH_, t, 0, Int(poff))


def amar_lora_apply[ADT: DType](
    x: Pointer[Scalar[ADT], MutAnyOrigin], A: P32, B: P32, y: P32, n_in: Int32, n_out: Int32, rank: Int32, scale: Float32,
):
    var tid = Int(thread_idx.x)
    var lane = Int(lane_id())
    var wave = tid // WARP_SIZE
    var t = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[LORA_RMAX]())
    var j = wave
    while j < Int(rank):
        var acc = Float32(0)
        var i = lane
        while i < Int(n_in):
            acc += A[unsafe_offset = j * Int(n_in) + i] * x[unsafe_offset=i].cast[f32]()
            i += WARP_SIZE
        var tot = warp.sum(acc)
        if lane == 0:
            t[j] = rebind[t.ElementType](tot)
        j += LORA_WAVES
    barrier()
    var row = Int(block_idx.x) * LORA_BLOCK + tid
    if row < Int(n_out):
        var acc2 = Float32(0)
        for q in range(Int(rank)):
            acc2 += B[unsafe_offset = row * Int(rank) + q] * rebind[Scalar[f32]](t[q])
        y[unsafe_offset=row] = y[unsafe_offset=row] + scale * acc2


def amar_attn_score_logits[NAT: Int, HD_: Int, NQH_: Int, NKVH_: Int](
    Q: P32,
    Kc: Pointer[Scalar[KVT], MutAnyOrigin],
    tab: MutPointer[Scalar[DType.int32], MutAnyOrigin],
    W: P32,
    sums: P32,
    t_len: Int32,
    stride: Int32,
    scale: Float32,
    att_i: Int32,
):
    var h = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lane = Int(lane_id())
    var wave = tid // WARP_SIZE
    var kvh = h // (NQH_ // NKVH_)
    var qs = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[HD_]())
    var red = stack_allocation[f32, address_space = AddressSpace.SHARED](row_major[SCORE_BLOCK // WARP_SIZE]())
    if tid < HD_:
        qs[tid] = rebind[qs.ElementType](Q[unsafe_offset = h * HD_ + tid])
    barrier()
    var T = Int(t_len)
    var mx = Float32(-3.4e38)
    var t = tid
    while t < T:
        var kb = kv_tab_off[NAT, HD_, NKVH_](tab, t, Int(att_i), kvh)
        var acc = Float32(0)
        for d in range(HD_):
            acc += rebind[Scalar[f32]](qs[d]) * Kc[unsafe_offset = kb + d].cast[f32]()
        var s = acc * scale
        W[unsafe_offset = h * Int(stride) + t] = s
        mx = max(mx, s)
        t += SCORE_BLOCK
    var wm = warp.max(mx)
    if lane == 0:
        red[wave] = rebind[red.ElementType](wm)
    barrier()
    var m = Float32(-3.4e38)
    comptime for w in range(SCORE_BLOCK // WARP_SIZE):
        m = max(m, rebind[Scalar[f32]](red[w]))
    barrier()
    var sm = Float32(0)
    t = tid
    while t < T:
        var e = exp(W[unsafe_offset = h * Int(stride) + t] - m)
        W[unsafe_offset = h * Int(stride) + t] = e
        sm += e
        t += SCORE_BLOCK
    var ws = warp.sum(sm)
    if lane == 0:
        red[wave] = rebind[red.ElementType](ws)
    barrier()
    var total = Float32(0)
    comptime for w in range(SCORE_BLOCK // WARP_SIZE):
        total += rebind[Scalar[f32]](red[w])
    if tid == 0:
        sums[unsafe_offset=h] = total


def amar_attn_score[NQH_: Int](W: P32, sums: P32, score: P32, t_len: Int32, stride: Int32):
    var t = Int(block_idx.x) * SCORE_BLOCK + Int(thread_idx.x)
    if t >= Int(t_len):
        return
    var best = Float32(0)
    for h in range(NQH_):
        best = max(best, W[unsafe_offset = h * Int(stride) + t] / sums[unsafe_offset=h])
    score[unsafe_offset=t] = score[unsafe_offset=t] + best


def amar_kv_gather[NAT: Int, HD_: Int, NKVH_: Int](
    Kc: Pointer[Scalar[KVT], MutAnyOrigin],
    Vc: Pointer[Scalar[KVT], MutAnyOrigin],
    tab: MutPointer[Scalar[DType.int32], MutAnyOrigin],
    keep: Pointer[Int32, MutAnyOrigin],
    scratch: Pointer[Scalar[KVT], MutAnyOrigin],
    nkeep: Int32,
    att_i: Int32,
):
    var kvh = Int(block_idx.x)
    var which = Int(block_idx.y)
    var j = Int(block_idx.z)
    var d = Int(thread_idx.x)
    var src = kv_tab_off[NAT, HD_, NKVH_](tab, Int(keep[unsafe_offset=j]), Int(att_i), kvh) + d
    var dst = ((which * NKVH_ + kvh) * Int(nkeep) + j) * HD_ + d
    if which == 0:
        scratch[unsafe_offset=dst] = Kc[unsafe_offset=src]
    else:
        scratch[unsafe_offset=dst] = Vc[unsafe_offset=src]


def amar_kv_scatter[NAT: Int, HD_: Int, NKVH_: Int](
    Kc: Pointer[Scalar[KVT], MutAnyOrigin],
    Vc: Pointer[Scalar[KVT], MutAnyOrigin],
    tab: MutPointer[Scalar[DType.int32], MutAnyOrigin],
    scratch: Pointer[Scalar[KVT], MutAnyOrigin],
    nkeep: Int32,
    att_i: Int32,
):
    var kvh = Int(block_idx.x)
    var which = Int(block_idx.y)
    var j = Int(block_idx.z)
    var d = Int(thread_idx.x)
    var dst = kv_tab_off[NAT, HD_, NKVH_](tab, j, Int(att_i), kvh) + d
    var src = ((which * NKVH_ + kvh) * Int(nkeep) + j) * HD_ + d
    if which == 0:
        Kc[unsafe_offset=dst] = scratch[unsafe_offset=src]
    else:
        Vc[unsafe_offset=dst] = scratch[unsafe_offset=src]
