"""Muse-Glimmer decode engine: one token per step, K-quant weights read from GGUF in place, f32 activations.

Pack: tools/muse-glimmer-pack.mojo (index.txt, profile.txt, profile.mojo, pack.bin -> the GGUF).
Attention: 3:1 sliding window (WIN=2048, NORM RoPE) to full (NoPE), 32Q / 2KV GQA, hd=128.
Gate: sigmoid(attn_gate @ attn_inp) * attn_out before attn_output.
Post-norms: post_attention_norm and post_ffw_norm with eps=1e-8.
Head: output_norm -> output (Q6_K) -> * LOGIT_SCALE -> tanh_softcap(SOFTCAP).

Build: ./.venv/bin/mojo build serve/muse_glimmer.mojo -I PACKDIR -I . -I kernels -I serve -I tools -o .work/muse-glimmer/engine
"""
from std.collections import Dict
from std.ffi import c_ssize_t, external_call
from std.math import ceildiv
from std.sys import get_defined_int
from std.memory import bitcast
from std.os import getenv, setenv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from layout import TileTensor, row_major
from serve_proto import read_line, is_cancel_line, idle_cancel_note, parse_request, default_sample_params, json_key, SampleParams
from sample import amar_sample_row, SAMP_THREADS
from wire import err_line, window_exceeded, window_error
from matmul_skinny import ROW_WAVES, ROW_THREADS
from gemv_kq import amar_gemv_kq, amar_gemv_kq_splitk, amar_gemv_kq_gateup, amar_gemv_kq_rows, amar_gemv_kq_rows_fdot2, GT_Q4K, GT_Q5K, GT_Q6K
from gemma4_ops import g4_rmsnorm, NT, RMS_W, RMS_RES, F32P, I32P
from mg_ops import (mg_embed_kq, mg_rope_norm, mg_kv_write, mg_gate_mul, mg_scale_softcap, mg_attn_decode,
    mg_embed_kq_batch, mg_rope_norm_batch, mg_kv_write_batch, mg_silu_mul, mg_attn_batch, mg_attn_batch_tiled, ATTN_TILE, mg_f32_to_bf16, mg_f32_to_f16, MG_NT, KVP, KVQ8, KVDT)
from matmul_prefill_kq import amar_matmul_prefill_kq, amar_matmul_prefill_kq_coal
from matmul_prefill_lds import LDS_WAVES, LDS_THREADS
from dflash import DFlash, NB as DF_NB
from dattn import KVPAGE
from spark_kernels import amar_argmax_part, amar_argmax_final
from elementwise import amar_tok_copy
from q4x_kernels import UP
from profile import H, VOCAB, NL, NQH, NKVH, HD, WIN, FFN_MAX, NS_SLOTS, NF_SLOTS, EPS, BASE_S, LOGIT_SCALE, SOFTCAP, TMAX

comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime POST_NORM_EPS = Float32(1e-8)
comptime QDIM = NQH * HD
comptime KVDIM = NKVH * HD
comptime TPAGES = TMAX // KVPAGE
comptime FL = row_major[1 << 27]()
comptime AM_NB = 128
comptime am_l = row_major[AM_NB]()
comptime tok_l = row_major[TMAX]()
comptime v_l = row_major[VOCAB]()
comptime sx_l = row_major[1, VOCAB]()
comptime so_l = row_major[1]()

comptime k_amax = amar_argmax_part[AM_NB, type_of(v_l), type_of(am_l), type_of(am_l)]
comptime k_afin = amar_argmax_final[AM_NB, type_of(am_l), type_of(am_l), type_of(tok_l)]
comptime k_samp = amar_sample_row[type_of(sx_l), type_of(so_l), type_of(so_l)]
comptime k_tokcp = amar_tok_copy[type_of(so_l), type_of(tok_l)]
comptime REFUSED = ["logit_bias", "typical_p", "top_n_sigma", "dynatemp_range", "dynatemp_exponent", "dry_multiplier", "dry_base",
    "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers", "xtc_probability", "xtc_threshold", "psv_scale", "psv_seed",
    "fuse_mode", "dola_layer", "dola_alpha", "dola_beta", "regex", "think_budget", "think_entropy", "think_entropy_run", "lora"]

# activation arena, f32 offsets (R_PF = 16: WMMA prefill + DFlash2 NB=16 verify; Q5_K fallback chunks by R_KQ=8)
comptime R_PF = get_defined_int["BARO_R_PF_DEF", 16]()
comptime R_KQ = 8
comptime O_X = 0
comptime O_HB = O_X + R_PF * H
comptime O_AB = O_HB + R_PF * H
comptime O_QB = O_AB + R_PF * H
comptime O_KB = O_QB + R_PF * QDIM
comptime O_VB = O_KB + R_PF * KVDIM
comptime O_OB = O_VB + R_PF * KVDIM
comptime O_ATB = O_OB + R_PF * QDIM
comptime O_GB = O_ATB + R_PF * QDIM
comptime O_UB = O_GB + R_PF * FFN_MAX
comptime O_BF = O_UB + R_PF * FFN_MAX  # bf16 scratch [R_PF, FFN_MAX] -> R_PF * FFN_MAX // 2 f32s
comptime O_LOG = O_BF + (R_PF * FFN_MAX) // 2
comptime O_AM = O_LOG + R_PF * VOCAB
comptime ACT_N = O_AM + 2 * AM_NB

comptime NAMES = [
    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_gate",
    "attn_q_norm", "attn_k_norm", "attn_output", "post_attention_norm",
    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm"
]
comptime W_AN = 0
comptime W_Q = 1
comptime W_K = 2
comptime W_V = 3
comptime W_AG = 4
comptime W_QN = 5
comptime W_KN = 6
comptime W_O = 7
comptime W_PAN = 8
comptime W_FN = 9
comptime W_G = 10
comptime W_U = 11
comptime W_D = 12
comptime W_PFN = 13


@fieldwise_init
struct Layer(Copyable, Movable):
    var swa: Bool
    var slot: Int
    var ffn: Int
    var w: List[Int]
    var gt: List[Int]


@fieldwise_init
struct Eng(Movable):
    var layers: List[Layer]
    var emb: Int
    var emb_gt: Int
    var out_norm: Int
    var out_w: Int
    var out_gt: Int
    var a: Int
    var ks: Int
    var vs: Int
    var kf: Int
    var vf: Int
    var kss: Int
    var vss: Int
    var kfs: Int
    var vfs: Int
    var tab: Int
    var tabp: Int
    var toks: Int
    var pred: Int
    var n_prompt: Int
    var samp_tok: Int
    var samp_prob: Int
    var dflash_on: Bool
    var dflash_taps: DeviceBuffer[f32]

    def f(self, o: Int) -> Int:
        return self.a + 4 * o


def read_ids(path: String) raises -> List[Int]:
    var ids = List[Int]()
    for w in open(path, "r").read().replace(",", " ").replace("\n", " ").split(" "):
        if w.byte_length() > 0:
            ids.append(Int(String(w)))
    return ids^


def load(ctx: DeviceContext, packdir: String, mut off: Dict[String, Int], mut gts: Dict[String, Int]) raises -> DeviceBuffer[DType.uint8]:
    var lo = Int.MAX
    var hi = 0
    for line in open(packdir + "/index.txt", "r").read().splitlines():
        var p = line.split(" ")
        var name = String(p[0])
        var gt = Int(String(p[1]))
        var o = Int(String(p[2]))
        var sz = Int(String(p[3]))
        off[name] = o
        gts[name] = gt
        lo = min(lo, o)
        hi = max(hi, o + sz)
    for k in List(off.keys()):
        off[k] = off[k] - lo
    var total = hi - lo
    var wbuf = ctx.enqueue_create_buffer[DType.uint8](total)
    comptime CHUNK = 1 << 28
    var s0 = ctx.enqueue_create_host_buffer[DType.uint8](CHUNK)
    var s1 = ctx.enqueue_create_host_buffer[DType.uint8](CHUNK)
    ctx.synchronize()
    var t0 = perf_counter_ns()
    with open(packdir + "/pack.bin", "r") as f:
        var fd = f._get_raw_fd()
        var done = 0
        var flip = False
        while done < total:
            var want = min(CHUNK, total - done)
            var sb = s1 if flip else s0
            ctx.synchronize()
            var got = 0
            while got < want:
                var r = external_call["pread", c_ssize_t](fd, sb.unsafe_ptr().unsafe_offset(got), want - got, Int64(lo + done + got))
                if r <= 0:
                    raise Error("short read of pack.bin")
                got += Int(r)
            var dslice = DeviceBuffer[DType.uint8](ctx, wbuf.unsafe_ptr().unsafe_offset(done), want, owning=False)
            ctx.enqueue_copy(dst_buf=dslice, src_buf=sb.create_sub_buffer[DType.uint8](0, want) if want != CHUNK else sb)
            done += want
            flip = not flip
    ctx.synchronize()
    print("pack loaded", total, "bytes in", Float64(perf_counter_ns() - t0) / 1e9, "s")
    return wbuf^


def ftt(ctx: DeviceContext, a: Int) -> TileTensor[f32, type_of(FL), MutAnyOrigin]:
    return rebind[TileTensor[f32, type_of(FL), MutAnyOrigin]](TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=a), 1 << 27, owning=False), FL))


def ftt2[K: Int](ctx: DeviceContext, a: Int) -> TileTensor[f32, type_of(row_major[1, K]()), MutAnyOrigin]:
    comptime L = row_major[1, K]()
    return rebind[TileTensor[f32, type_of(L), MutAnyOrigin]](TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=a), K, owning=False), L))


def ftt1[N: Int](ctx: DeviceContext, a: Int) -> TileTensor[f32, type_of(row_major[N]()), MutAnyOrigin]:
    comptime L = row_major[N]()
    return rebind[TileTensor[f32, type_of(L), MutAnyOrigin]](TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=a), N, owning=False), L))


def gemv_kq[K: Int, N: Int, S: Int = 1](ctx: DeviceContext, gt: Int, w: Int, x: Int, y: Int) raises:
    if S > 1 and getenv("BARO_GEMV_S1", "0") == "1":
        gemv_kq[K, N, 1](ctx, gt, w, x, y)
        return
    var xt = ftt2[K](ctx, x)
    var yt = ftt1[N](ctx, y)
    var wp = UP(unsafe_from_address=w)
    comptime if S > 1:
        var gd = ceildiv(N, ROW_WAVES // S)
        if gt == GT_Q4K:
            comptime k4 = amar_gemv_kq_splitk[GT_Q4K, GT_Q4K, S, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k4](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=gd, block_dim=ROW_THREADS)
        elif gt == GT_Q5K:
            comptime k5 = amar_gemv_kq_splitk[GT_Q5K, GT_Q5K, S, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k5](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=gd, block_dim=ROW_THREADS)
        elif gt == GT_Q6K:
            comptime k6 = amar_gemv_kq_splitk[GT_Q6K, GT_Q6K, S, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k6](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=gd, block_dim=ROW_THREADS)
        else:
            raise Error("gemv_kq: unsupported gtype " + String(gt))
    else:
        if gt == GT_Q4K:
            comptime k4 = amar_gemv_kq[GT_Q4K, GT_Q4K, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k4](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q5K:
            comptime k5 = amar_gemv_kq[GT_Q5K, GT_Q5K, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k5](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q6K:
            comptime k6 = amar_gemv_kq[GT_Q6K, GT_Q6K, 0, type_of(xt.layout), type_of(yt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k6](xt, wp, yt, yt, Int32(N), Int32(K), Int32(N), Int32(0), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        else:
            raise Error("gemv_kq: unsupported gtype " + String(gt))


def gateup_kq[K: Int, N: Int](ctx: DeviceContext, gt: Int, wg: Int, wu: Int, x: Int, y: Int) raises:
    var xt = ftt2[K](ctx, x)
    var yt = ftt1[N](ctx, y)
    var pg = UP(unsafe_from_address=wg)
    var pu = UP(unsafe_from_address=wu)
    if gt == GT_Q4K:
        comptime k4 = amar_gemv_kq_gateup[GT_Q4K, False, type_of(xt.layout), type_of(yt.layout), ADT=f32]
        ctx.enqueue_function[k4](xt, pg, pu, yt, Int32(N), Int32(K), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
    elif gt == GT_Q5K:
        comptime k5 = amar_gemv_kq_gateup[GT_Q5K, False, type_of(xt.layout), type_of(yt.layout), ADT=f32]
        ctx.enqueue_function[k5](xt, pg, pu, yt, Int32(N), Int32(K), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
    elif gt == GT_Q6K:
        comptime k6 = amar_gemv_kq_gateup[GT_Q6K, False, type_of(xt.layout), type_of(yt.layout), ADT=f32]
        ctx.enqueue_function[k6](xt, pg, pu, yt, Int32(N), Int32(K), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
    else:
        raise Error("gateup_kq: unsupported gtype " + String(gt))


def gemv_kq_rows[K: Int, N: Int](ctx: DeviceContext, gt: Int, w: Int, x: Int, y: Int, m: Int, bf: Int = 0) raises:
    var wp = UP(unsafe_from_address=w)
    if bf != 0 and getenv("BARO_FDOT2", "0") == "1":
        comptime F16P = Pointer[Float16, MutAnyOrigin]
        comptime a_l = row_major[R_PF, K]()
        comptime c_l = row_major[R_PF * N]()
        ctx.enqueue_function[mg_f32_to_f16](F32P(unsafe_from_address=x), F16P(unsafe_from_address=bf), Int32(m * K),
            grid_dim=ceildiv(m * K, MG_NT * 8), block_dim=MG_NT)
        var at = TileTensor(DeviceBuffer[DType.float16](ctx, F16P(unsafe_from_address=bf), R_PF * K, owning=False), a_l)
        var yt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=y), R_PF * N, owning=False), c_l)
        if gt == GT_Q4K:
            comptime kf4 = amar_gemv_kq_rows_fdot2[GT_Q4K, R_PF, type_of(at.layout), type_of(yt.layout)]
            ctx.enqueue_function[kf4](at, wp, yt, Int32(N), Int32(K), Int32(m), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q5K:
            comptime kf5 = amar_gemv_kq_rows_fdot2[GT_Q5K, R_PF, type_of(at.layout), type_of(yt.layout)]
            ctx.enqueue_function[kf5](at, wp, yt, Int32(N), Int32(K), Int32(m), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q6K:
            comptime kf6 = amar_gemv_kq_rows_fdot2[GT_Q6K, R_PF, type_of(at.layout), type_of(yt.layout)]
            ctx.enqueue_function[kf6](at, wp, yt, Int32(N), Int32(K), Int32(m), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        else:
            raise Error("gemv_kq_rows: unsupported gtype " + String(gt))
        return
    if m >= 2 and bf != 0 and getenv("BARO_NO_COAL", "0") != "1" and (gt == GT_Q4K or gt == GT_Q5K or gt == GT_Q6K):
        comptime BFP = Pointer[BFloat16, MutAnyOrigin]
        comptime a_l = row_major[R_PF, K]()
        comptime c_l = row_major[R_PF, N]()
        ctx.enqueue_function[mg_f32_to_bf16](F32P(unsafe_from_address=x), BFP(unsafe_from_address=bf), Int32(m * K),
            grid_dim=ceildiv(m * K, MG_NT * 8), block_dim=MG_NT)
        var at = TileTensor(DeviceBuffer[bf16](ctx, BFP(unsafe_from_address=bf), R_PF * K, owning=False), a_l)
        var yt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=y), R_PF * N, owning=False), c_l)
        var wv = Int(getenv("BARO_COAL_WV", "4"))
        if wv == 2:
            comptime BN2 = 32
            if gt == GT_Q4K:
                comptime kw4 = amar_matmul_prefill_kq_coal[GT_Q4K, 1, 2, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=2]
                ctx.enqueue_function[kw4](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN2), ceildiv(m, 16)), block_dim=64)
            elif gt == GT_Q5K:
                comptime kw5 = amar_matmul_prefill_kq_coal[GT_Q5K, 1, 2, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=2]
                ctx.enqueue_function[kw5](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN2), ceildiv(m, 16)), block_dim=64)
            else:
                comptime kw6 = amar_matmul_prefill_kq_coal[GT_Q6K, 1, 2, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=2]
                ctx.enqueue_function[kw6](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN2), ceildiv(m, 16)), block_dim=64)
        elif wv == 8:
            comptime BN8 = 128
            if gt == GT_Q4K:
                comptime kw4 = amar_matmul_prefill_kq_coal[GT_Q4K, 1, 8, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=8]
                ctx.enqueue_function[kw4](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN8), ceildiv(m, 16)), block_dim=256)
            elif gt == GT_Q5K:
                comptime kw5 = amar_matmul_prefill_kq_coal[GT_Q5K, 1, 8, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=8]
                ctx.enqueue_function[kw5](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN8), ceildiv(m, 16)), block_dim=256)
            else:
                comptime kw6 = amar_matmul_prefill_kq_coal[GT_Q6K, 1, 8, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=8]
                ctx.enqueue_function[kw6](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN8), ceildiv(m, 16)), block_dim=256)
        else:
            comptime BN4 = 64
            if gt == GT_Q4K:
                comptime kw4 = amar_matmul_prefill_kq_coal[GT_Q4K, 1, 4, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=4]
                ctx.enqueue_function[kw4](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN4), ceildiv(m, 16)), block_dim=128)
            elif gt == GT_Q5K:
                comptime kw5 = amar_matmul_prefill_kq_coal[GT_Q5K, 1, 4, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=4]
                ctx.enqueue_function[kw5](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN4), ceildiv(m, 16)), block_dim=128)
            else:
                comptime kw6 = amar_matmul_prefill_kq_coal[GT_Q6K, 1, 4, 1, 1, False, type_of(at.layout), type_of(yt.layout), WAVES=4]
                ctx.enqueue_function[kw6](at, wp, yt, Int32(m), Int32(N), Int32(K), grid_dim=(ceildiv(N, BN4), ceildiv(m, 16)), block_dim=128)
        return
    var r0 = 0
    while r0 < m:
        var cm = min(R_KQ, m - r0)
        var xt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=x + 4 * r0 * K), R_KQ * K, owning=False), row_major[R_KQ, K]())
        var yt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=y + 4 * r0 * N), R_KQ * N, owning=False), row_major[R_KQ * N]())
        if gt == GT_Q4K:
            comptime k4 = amar_gemv_kq_rows[GT_Q4K, R_KQ, type_of(xt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k4](xt, wp, yt, Int32(N), Int32(K), Int32(cm), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q5K:
            comptime k5 = amar_gemv_kq_rows[GT_Q5K, R_KQ, type_of(xt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k5](xt, wp, yt, Int32(N), Int32(K), Int32(cm), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        elif gt == GT_Q6K:
            comptime k6 = amar_gemv_kq_rows[GT_Q6K, R_KQ, type_of(xt.layout), type_of(yt.layout), ADT=f32]
            ctx.enqueue_function[k6](xt, wp, yt, Int32(N), Int32(K), Int32(cm), grid_dim=ceildiv(N, ROW_WAVES), block_dim=ROW_THREADS)
        else:
            raise Error("gemv_kq_rows: unsupported gtype " + String(gt))
        r0 += cm


def rms(ctx: DeviceContext, x: Int, w: Int, res: Int, dst: Int, rows: Int, n: Int, eps: Float32, flags: Int) raises:
    var wp = w if w != 0 else x
    var rp = res if res != 0 else x
    ctx.enqueue_function[g4_rmsnorm](F32P(unsafe_from_address=x), F32P(unsafe_from_address=wp), F32P(unsafe_from_address=rp),
        F32P(unsafe_from_address=dst), F32P(unsafe_from_address=x), Int32(n), eps, Int32(flags), grid_dim=rows, block_dim=NT)


def step(ctx: DeviceContext, e: Eng, pos: Int) raises:
    var x = e.f(O_X)
    var hb = e.f(O_HB)
    var ab = e.f(O_AB)
    var qb = e.f(O_QB)
    var kb = e.f(O_KB)
    var vb = e.f(O_VB)
    var ob = e.f(O_OB)
    var atb = e.f(O_ATB)
    var gb = e.f(O_GB)

    # token_embd + unweighted embd_norm
    var emb_slices = (H // 256) * 16
    if e.emb_gt == GT_Q4K:
        ctx.enqueue_function[mg_embed_kq[GT_Q4K]](UP(unsafe_from_address=e.emb), I32P(unsafe_from_address=e.toks),
            Int32(pos), F32P(unsafe_from_address=x), Int32(H), grid_dim=ceildiv(emb_slices, MG_NT), block_dim=MG_NT)
    elif e.emb_gt == GT_Q6K:
        ctx.enqueue_function[mg_embed_kq[GT_Q6K]](UP(unsafe_from_address=e.emb), I32P(unsafe_from_address=e.toks),
            Int32(pos), F32P(unsafe_from_address=x), Int32(H), grid_dim=ceildiv(emb_slices, MG_NT), block_dim=MG_NT)
    else:
        raise Error("unsupported emb_gt " + String(e.emb_gt))
    rms(ctx, x, 0, 0, x, 1, H, EPS, 0)

    for il in range(NL):
        ref L = e.layers[il]
        ref w = L.w
        ref gt = L.gt
        # Pre-attention norm -> attn_inp in hb
        rms(ctx, x, w[W_AN], 0, hb, 1, H, EPS, RMS_W)
        gemv_kq[H, QDIM, 2](ctx, gt[W_Q], w[W_Q], hb, qb)
        gemv_kq[H, KVDIM, 4](ctx, gt[W_K], w[W_K], hb, kb)
        gemv_kq[H, KVDIM, 4](ctx, gt[W_V], w[W_V], hb, vb)
        rms(ctx, qb, w[W_QN], 0, qb, NQH, HD, EPS, RMS_W)
        rms(ctx, kb, w[W_KN], 0, kb, NKVH, HD, EPS, RMS_W)

        var kc = e.ks if L.swa else e.kf
        var vc = e.vs if L.swa else e.vf
        var kscb = e.kss if L.swa else e.kfs
        var vscb = e.vss if L.swa else e.vfs

        if L.swa:
            ctx.enqueue_function[mg_rope_norm](F32P(unsafe_from_address=qb), F32P(unsafe_from_address=qb), Int32(HD), Int32(pos), BASE_S,
                grid_dim=NQH, block_dim=HD // 2)
            ctx.enqueue_function[mg_rope_norm](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=kb), Int32(HD), Int32(pos), BASE_S,
                grid_dim=NKVH, block_dim=HD // 2)
            comptime k_wkv_s = mg_kv_write[HD, NKVH, NS_SLOTS, TMAX]
            ctx.enqueue_function[k_wkv_s](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=vb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos), Int32(L.slot),
                grid_dim=NKVH, block_dim=HD)
            comptime k_att_s = mg_attn_decode[HD, NQH, NKVH, WIN, NS_SLOTS, TMAX]
            ctx.enqueue_function[k_att_s](F32P(unsafe_from_address=qb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=ob),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos + 1), Int32(L.slot),
                grid_dim=NQH, block_dim=MG_NT)
        else:
            comptime k_wkv_f = mg_kv_write[HD, NKVH, NF_SLOTS, TMAX]
            ctx.enqueue_function[k_wkv_f](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=vb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos), Int32(L.slot),
                grid_dim=NKVH, block_dim=HD)
            comptime k_att_f = mg_attn_decode[HD, NQH, NKVH, 0, NF_SLOTS, TMAX]
            ctx.enqueue_function[k_att_f](F32P(unsafe_from_address=qb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=ob),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos + 1), Int32(L.slot),
                grid_dim=NQH, block_dim=MG_NT)

        # attn_gate = sigmoid(W_AG @ attn_inp) * attn_out
        gemv_kq[H, QDIM, 2](ctx, gt[W_AG], w[W_AG], hb, atb)
        ctx.enqueue_function[mg_gate_mul](F32P(unsafe_from_address=ob), F32P(unsafe_from_address=atb), Int32(QDIM),
            grid_dim=ceildiv(QDIM, MG_NT), block_dim=MG_NT)
        gemv_kq[QDIM, H, 2](ctx, gt[W_O], w[W_O], ob, ab)
        rms(ctx, ab, w[W_PAN], x, x, 1, H, POST_NORM_EPS, RMS_W | RMS_RES)

        # FFN
        rms(ctx, x, w[W_FN], 0, hb, 1, H, EPS, RMS_W)
        gateup_kq[H, FFN_MAX](ctx, gt[W_G], w[W_G], w[W_U], hb, gb)
        gemv_kq[FFN_MAX, H, 2](ctx, gt[W_D], w[W_D], gb, ab)
        rms(ctx, ab, w[W_PFN], x, x, 1, H, POST_NORM_EPS, RMS_W | RMS_RES)
        if e.dflash_on and (il == 1 or il == 13 or il == 25 or il == 37 or il == 49):
            var tap_i = (il - 1) // 12
            ctx.enqueue_copy(
                dst_buf=e.dflash_taps.create_sub_buffer[f32](tap_i * DF_NB * H, H),
                src_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=x), H, owning=False),
            )


def step_batch(ctx: DeviceContext, e: Eng, pos0: Int, m: Int) raises:
    var x = e.f(O_X)
    var hb = e.f(O_HB)
    var ab = e.f(O_AB)
    var qb = e.f(O_QB)
    var kb = e.f(O_KB)
    var vb = e.f(O_VB)
    var ob = e.f(O_OB)
    var atb = e.f(O_ATB)
    var gb = e.f(O_GB)
    var ub = e.f(O_UB)
    var bf = e.f(O_BF)
    if getenv("BARO_VERIFY_F32", "0") == "1":
        bf = 0

    var emb_slices = (H // 256) * 16
    if e.emb_gt == GT_Q4K:
        ctx.enqueue_function[mg_embed_kq_batch[GT_Q4K]](UP(unsafe_from_address=e.emb), I32P(unsafe_from_address=e.toks),
            Int32(pos0), F32P(unsafe_from_address=x), Int32(H), grid_dim=(ceildiv(emb_slices, MG_NT), m), block_dim=MG_NT)
    elif e.emb_gt == GT_Q6K:
        ctx.enqueue_function[mg_embed_kq_batch[GT_Q6K]](UP(unsafe_from_address=e.emb), I32P(unsafe_from_address=e.toks),
            Int32(pos0), F32P(unsafe_from_address=x), Int32(H), grid_dim=(ceildiv(emb_slices, MG_NT), m), block_dim=MG_NT)
    else:
        raise Error("unsupported emb_gt " + String(e.emb_gt))
    rms(ctx, x, x, 0, x, m, H, EPS, 0)

    for il in range(NL):
        ref L = e.layers[il]
        ref w = L.w
        ref gt = L.gt
        rms(ctx, x, w[W_AN], 0, hb, m, H, EPS, RMS_W)
        gemv_kq_rows[H, QDIM](ctx, gt[W_Q], w[W_Q], hb, qb, m, bf)
        gemv_kq_rows[H, KVDIM](ctx, gt[W_K], w[W_K], hb, kb, m, bf)
        gemv_kq_rows[H, KVDIM](ctx, gt[W_V], w[W_V], hb, vb, m, bf)
        rms(ctx, qb, w[W_QN], 0, qb, m * NQH, HD, EPS, RMS_W)
        rms(ctx, kb, w[W_KN], 0, kb, m * NKVH, HD, EPS, RMS_W)

        var kc = e.ks if L.swa else e.kf
        var vc = e.vs if L.swa else e.vf
        var kscb = e.kss if L.swa else e.kfs
        var vscb = e.vss if L.swa else e.vfs
        if L.swa:
            ctx.enqueue_function[mg_rope_norm_batch](F32P(unsafe_from_address=qb), F32P(unsafe_from_address=qb),
                Int32(NQH), Int32(HD), Int32(pos0), BASE_S, grid_dim=(NQH, m), block_dim=HD // 2)
            ctx.enqueue_function[mg_rope_norm_batch](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=kb),
                Int32(NKVH), Int32(HD), Int32(pos0), BASE_S, grid_dim=(NKVH, m), block_dim=HD // 2)
            comptime k_wkv_s = mg_kv_write_batch[HD, NKVH, NS_SLOTS, TMAX]
            ctx.enqueue_function[k_wkv_s](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=vb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot),
                grid_dim=(NKVH, m), block_dim=HD)
            comptime if ATTN_TILE:
                comptime k_att_s = mg_attn_batch_tiled[HD, NQH, NKVH, WIN, NS_SLOTS, TMAX]
                ctx.enqueue_function[k_att_s](F32P(unsafe_from_address=qb),
                    KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                    F32P(unsafe_from_address=ob),
                    F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                    I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot), Int32(m),
                    grid_dim=(NQH, (m + 7) // 8), block_dim=MG_NT)
            else:
                comptime k_att_s = mg_attn_batch[HD, NQH, NKVH, WIN, NS_SLOTS, TMAX]
                ctx.enqueue_function[k_att_s](F32P(unsafe_from_address=qb),
                    KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                    F32P(unsafe_from_address=ob),
                    F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                    I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot),
                    grid_dim=(NQH, m), block_dim=MG_NT)
        else:
            comptime k_wkv_f = mg_kv_write_batch[HD, NKVH, NF_SLOTS, TMAX]
            ctx.enqueue_function[k_wkv_f](F32P(unsafe_from_address=kb), F32P(unsafe_from_address=vb),
                KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot),
                grid_dim=(NKVH, m), block_dim=HD)
            comptime if ATTN_TILE:
                comptime k_att_f = mg_attn_batch_tiled[HD, NQH, NKVH, 0, NF_SLOTS, TMAX]
                ctx.enqueue_function[k_att_f](F32P(unsafe_from_address=qb),
                    KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                    F32P(unsafe_from_address=ob),
                    F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                    I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot), Int32(m),
                    grid_dim=(NQH, (m + 7) // 8), block_dim=MG_NT)
            else:
                comptime k_att_f = mg_attn_batch[HD, NQH, NKVH, 0, NF_SLOTS, TMAX]
                ctx.enqueue_function[k_att_f](F32P(unsafe_from_address=qb),
                    KVP(unsafe_from_address=kc), KVP(unsafe_from_address=vc),
                    F32P(unsafe_from_address=ob),
                    F32P(unsafe_from_address=kscb), F32P(unsafe_from_address=vscb),
                    I32P(unsafe_from_address=e.tab), Int32(pos0), Int32(L.slot),
                    grid_dim=(NQH, m), block_dim=MG_NT)

        gemv_kq_rows[H, QDIM](ctx, gt[W_AG], w[W_AG], hb, atb, m, bf)
        ctx.enqueue_function[mg_gate_mul](F32P(unsafe_from_address=ob), F32P(unsafe_from_address=atb), Int32(m * QDIM),
            grid_dim=ceildiv(m * QDIM, MG_NT), block_dim=MG_NT)
        gemv_kq_rows[QDIM, H](ctx, gt[W_O], w[W_O], ob, ab, m, bf)
        rms(ctx, ab, w[W_PAN], x, x, m, H, POST_NORM_EPS, RMS_W | RMS_RES)

        rms(ctx, x, w[W_FN], 0, hb, m, H, EPS, RMS_W)
        gemv_kq_rows[H, FFN_MAX](ctx, gt[W_G], w[W_G], hb, gb, m, bf)
        gemv_kq_rows[H, FFN_MAX](ctx, gt[W_U], w[W_U], hb, ub, m, bf)
        ctx.enqueue_function[mg_silu_mul](F32P(unsafe_from_address=gb), F32P(unsafe_from_address=ub), Int32(m * FFN_MAX),
            grid_dim=ceildiv(m * FFN_MAX, MG_NT), block_dim=MG_NT)
        gemv_kq_rows[FFN_MAX, H](ctx, gt[W_D], w[W_D], gb, ab, m, bf)
        rms(ctx, ab, w[W_PFN], x, x, m, H, POST_NORM_EPS, RMS_W | RMS_RES)
        if e.dflash_on and (il == 1 or il == 13 or il == 25 or il == 37 or il == 49):
            var tap_i = (il - 1) // 12
            ctx.enqueue_copy(
                dst_buf=e.dflash_taps.create_sub_buffer[f32](tap_i * DF_NB * H, m * H),
                src_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=x), m * H, owning=False),
            )


def prefill_prompt(ctx: DeviceContext, e: Eng, mut df: Optional[DFlash], n_prompt: Int, start: Int = 0) raises:
    var pos0 = start
    var last_m = 1
    while pos0 < n_prompt:
        var m = min(R_PF, n_prompt - pos0)
        if e.dflash_on:
            m = min(m, DF_NB)
        if m == 1:
            step(ctx, e, pos0)
        else:
            step_batch(ctx, e, pos0, m)
        if e.dflash_on:
            dflash_inject_window(ctx, e, df.value(), pos0, m)
            var tapdump = getenv("BARO_DF_TAPDUMP", "")
            if tapdump != "":
                var hh = ctx.enqueue_create_host_buffer[f32](5 * m * H)
                for t_i in range(5):
                    ctx.enqueue_copy(dst_buf=hh.create_sub_buffer[f32](t_i * m * H, m * H),
                        src_buf=e.dflash_taps.create_sub_buffer[f32](t_i * DF_NB * H, m * H))
                ctx.synchronize()
                with open(tapdump, "a") as f:
                    for r in range(m):
                        for t_i in range(5):
                            for c in range(H):
                                var bits = bitcast[DType.uint32, 1](SIMD[f32, 1](hh[t_i * m * H + r * H + c]))[0]
                                var bb = List[UInt8]()
                                for bi in range(4):
                                    bb.append(UInt8((bits >> UInt32(bi * 8)) & UInt32(0xFF)))
                                f.write_bytes(bb^)
        last_m = m
        pos0 += m
    if last_m > 1:
        var x = e.f(O_X)
        ctx.enqueue_copy(
            dst_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=x), H, owning=False),
            src_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=x + 4 * (last_m - 1) * H), H, owning=False),
        )


def dflash_inject_window(ctx: DeviceContext, e: Eng, mut df: DFlash, pos0: Int, n: Int) raises:
    if not e.dflash_on or n <= 0:
        return
    var posv = List[Int]()
    for i in range(n):
        posv.append(pos0 + i)
    var feat = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(e.dflash_taps.unsafe_ptr()))
    df.inject(ctx, feat, posv, Optional[DeviceBuffer[f32]](e.dflash_taps))


def head_batch(
    ctx: DeviceContext, e: Eng, pos0: Int, m: Int, sp: SampleParams,
    mut samp_h: HostBuffer[DType.int32], mut pred_h: HostBuffer[DType.int32], mut out_toks: List[Int],
) raises:
    var x = e.f(O_X)
    var hb = e.f(O_HB)
    var bf = e.f(O_BF)
    if getenv("BARO_VERIFY_F32", "0") == "1":
        bf = 0
    var log = e.f(O_LOG)
    var am = e.f(O_AM)
    rms(ctx, x, e.out_norm, 0, hb, m, H, EPS, RMS_W)
    gemv_kq_rows[H, VOCAB](ctx, e.out_gt, e.out_w, hb, log, m, bf)
    ctx.enqueue_function[mg_scale_softcap](F32P(unsafe_from_address=log), Int32(m * VOCAB), LOGIT_SCALE, SOFTCAP,
        grid_dim=ceildiv(m * VOCAB, MG_NT), block_dim=MG_NT)
    out_toks.clear()
    if sp.temperature > 0:
        var So = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.samp_tok), 1, owning=False), so_l)
        var Sp = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=e.samp_prob), 1, owning=False), so_l)
        for r in range(m):
            var l2 = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log + 4 * r * VOCAB), VOCAB, owning=False), sx_l)
            ctx.enqueue_function[k_samp](l2, So, Sp, Int32(VOCAB), Float32(sp.temperature), Int32(sp.top_k), Float32(sp.top_p), Float32(sp.min_p), sp.seed, UInt64(pos0 + r),
                grid_dim=1, block_dim=SAMP_THREADS)
            ctx.enqueue_copy(dst_buf=samp_h, src_buf=DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.samp_tok), 1, owning=False))
            ctx.synchronize()
            out_toks.append(Int(samp_h[0]))
    else:
        var av = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=am), AM_NB, owning=False), am_l)
        var ai = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=am + 4 * AM_NB), AM_NB, owning=False), am_l)
        var pr = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.pred), TMAX, owning=False), tok_l)
        var tk = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.toks), TMAX, owning=False), tok_l)
        for r in range(m):
            var lt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log + 4 * r * VOCAB), VOCAB, owning=False), v_l)
            ctx.enqueue_function[k_amax](lt, av, ai, Int32(VOCAB), grid_dim=AM_NB, block_dim=MG_NT)
            ctx.enqueue_function[k_afin](av, ai, tk, pr, Int32(pos0 + r + 1), Int32(-1), grid_dim=1, block_dim=32)
            if getenv("BARO_LOGIT_DUMP_POS", "-1") == String(pos0 + r):
                var lh = ctx.enqueue_create_host_buffer[f32](VOCAB)
                ctx.enqueue_copy(dst_buf=lh, src_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log + 4 * r * VOCAB), VOCAB, owning=False))
                ctx.synchronize()
                var b1 = 0; var v1 = lh[0]; var b2 = 0; var v2 = Float32(-1e30)
                for i in range(VOCAB):
                    var v = lh[i]
                    if v > v1:
                        v2 = v1; b2 = b1; v1 = v; b1 = i
                    elif v > v2:
                        v2 = v; b2 = i
                print("logitdump pos", pos0 + r, "top1", b1, v1, "top2", b2, v2)
        ctx.enqueue_copy(dst_buf=pred_h.create_sub_buffer[DType.int32](pos0 + 1, m),
            src_buf=DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.pred + 4 * (pos0 + 1)), m, owning=False))
        ctx.synchronize()
        for r in range(m):
            out_toks.append(Int(pred_h[pos0 + 1 + r]))


def head(ctx: DeviceContext, e: Eng, pos: Int, force_tok: Int, sp: SampleParams) raises:
    var x = e.f(O_X)
    var hb = e.f(O_HB)
    var log = e.f(O_LOG)
    var am = e.f(O_AM)
    rms(ctx, x, e.out_norm, 0, hb, 1, H, EPS, RMS_W)
    if getenv("BARO_HEAD_S2", "0") == "1":
        gemv_kq[H, VOCAB, 2](ctx, e.out_gt, e.out_w, hb, log)
    else:
        gemv_kq[H, VOCAB, 1](ctx, e.out_gt, e.out_w, hb, log)
    ctx.enqueue_function[mg_scale_softcap](F32P(unsafe_from_address=log), Int32(VOCAB), LOGIT_SCALE, SOFTCAP,
        grid_dim=ceildiv(VOCAB, MG_NT), block_dim=MG_NT)
    var l2 = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log), VOCAB, owning=False), sx_l)
    if sp.temperature > 0:
        var So = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.samp_tok), 1, owning=False), so_l)
        var Sp = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=e.samp_prob), 1, owning=False), so_l)
        ctx.enqueue_function[k_samp](l2, So, Sp, Int32(VOCAB), Float32(sp.temperature), Int32(sp.top_k), Float32(sp.top_p), Float32(sp.min_p), sp.seed, UInt64(pos),
            grid_dim=1, block_dim=SAMP_THREADS)
        ctx.enqueue_function[k_tokcp](So, TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.toks), TMAX, owning=False), tok_l), Int32(0), Int32(pos + 1), Int32(1),
            grid_dim=1, block_dim=32)
        return
    var lt = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log), VOCAB, owning=False), v_l)
    var av = TileTensor(DeviceBuffer[f32](ctx, F32P(unsafe_from_address=am), AM_NB, owning=False), am_l)
    var ai = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=am + 4 * AM_NB), AM_NB, owning=False), am_l)
    var pr = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.pred), TMAX, owning=False), tok_l)
    var tk = TileTensor(DeviceBuffer[DType.int32](ctx, I32P(unsafe_from_address=e.toks), TMAX, owning=False), tok_l)
    ctx.enqueue_function[k_amax](lt, av, ai, Int32(VOCAB), grid_dim=AM_NB, block_dim=MG_NT)
    ctx.enqueue_function[k_afin](av, ai, tk, pr, Int32(pos + 1), Int32(force_tok), grid_dim=1, block_dim=32)
    if getenv("BARO_LOGIT_DUMP_POS", "-1") == String(pos):
        var lh = ctx.enqueue_create_host_buffer[f32](VOCAB)
        ctx.enqueue_copy(dst_buf=lh, src_buf=DeviceBuffer[f32](ctx, F32P(unsafe_from_address=log), VOCAB, owning=False))
        ctx.synchronize()
        var b1 = 0; var v1 = lh[0]; var b2 = 0; var v2 = Float32(-1e30)
        for i in range(VOCAB):
            var v = lh[i]
            if v > v1:
                v2 = v1; b2 = b1; v1 = v; b1 = i
            elif v > v2:
                v2 = v; b2 = i
        print("logitdump pos", pos, "top1", b1, v1, "top2", b2, v2)


def serve(
    ctx: DeviceContext, e: Eng, mut df: Optional[DFlash],
    mut toks_h: HostBuffer[DType.int32], toks_d: DeviceBuffer[DType.int32], mut pred_h: HostBuffer[DType.int32],
) raises:
    var tok1 = ctx.enqueue_create_host_buffer[DType.int32](1)
    var spec_k = (DF_NB - 1) if e.dflash_on else 0
    print("{\"ready\":true,\"tmax\":" + String(TMAX) + ",\"mrows\":1,\"kmax\":0,\"spec_k\":" + String(spec_k) + ",\"pack\":\"muse-glimmer\"}")
    var a_toks = List[Int]()
    var prev_seq = List[Int]()
    while True:
        var line = read_line(0)
        if not line:
            break
        var l = line.value()
        var c = is_cancel_line(l)
        if c[0]:
            print(idle_cancel_note(c[1]))
            continue
        var id = 0
        var prompt = List[Int]()
        var n = 0
        var spec = False
        var has_spec = False
        var stop = List[List[Int]]()
        var ckpt = List[Int]()
        var sample = default_sample_params()
        var s1 = String()
        var s2 = String()
        var sp = False
        var m1 = String()
        var m2 = String()
        var mp = 0
        var now = Int64(0)
        var perr = parse_request(l, id, prompt, n, spec, has_spec, stop, ckpt, sample, s1, s2, sp, m1, m2, mp, now)
        if perr == "":
            var names = materialize[REFUSED]()
            for k in range(len(names)):
                if json_key(l, String(names[k])) >= 0:
                    perr = String(names[k]) + ": not served by muse-glimmer (temperature, top_k, top_p, min_p and seed only)"
                    break
        if perr == "" and (len(prompt) == 0 or n < 1):
            perr = "empty prompt or n < 1"
        if perr == "" and window_exceeded(len(prompt), n, TMAX):
            perr = window_error(len(prompt), n, TMAX)
        if perr != "":
            print(err_line(id, perr))
            continue
        for i in range(len(prompt)):
            toks_h[i] = Int32(prompt[i])
        ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
        var t0 = perf_counter_ns()
        if e.dflash_on and (not has_spec or spec):
            df.value().reset()
        var resume = 0
        if not e.dflash_on and len(prev_seq) >= 1024:
            var lim = min(len(prompt), len(prev_seq))
            var kk = 0
            while kk < lim and prompt[kk] == prev_seq[kk]:
                kk += 1
            if kk >= 1024:
                resume = min(kk, len(prompt) - 1)
        prefill_prompt(ctx, e, df, len(prompt), resume)
        ctx.synchronize()
        var t1 = perf_counter_ns()
        var gen = List[Int]()
        var finish = String("length")
        if e.dflash_on and (not has_spec or spec):
            head(ctx, e, len(prompt) - 1, -1, sample)
            ctx.enqueue_copy(dst_buf=tok1, src_buf=toks_d.create_sub_buffer[DType.int32](len(prompt), 1))
            ctx.synchronize()
            var a0 = Int(tok1[0])
            gen.append(a0)
            print("{\"id\":" + String(id) + ",\"tok\":" + String(a0) + "}")
            var hit0 = False
            for s in stop:
                if len(s) > 0 and len(s) <= len(gen):
                    var eq = True
                    for kk in range(len(s)):
                        if gen[len(gen) - len(s) + kk] != s[kk]:
                            eq = False
                    hit0 = hit0 or eq
            if hit0:
                finish = "stop"
            else:
                var g = a0
                while len(gen) < n and finish == "length":
                    var apos = len(prompt) + len(gen) - 1
                    var k = min(DF_NB - 1, n - len(gen))
                    var win = List[Int]()
                    win.append(g)
                    if k > 0:
                        df.value().draft(ctx, g, apos)
                        var ids = df.value().walk()
                        var nd = min(len(ids), k)
                        for j in range(nd):
                            win.append(ids[j])
                    var m = len(win)
                    for j in range(m):
                        toks_h[apos + j] = Int32(win[j])
                    ctx.enqueue_copy(
                        dst_buf=toks_d.create_sub_buffer[DType.int32](apos, m),
                        src_buf=toks_h.create_sub_buffer[DType.int32](apos, m),
                    )
                    if m == 1:
                        step(ctx, e, apos)
                        head(ctx, e, apos, -1, sample)
                        ctx.enqueue_copy(dst_buf=tok1, src_buf=toks_d.create_sub_buffer[DType.int32](apos + 1, 1))
                        ctx.synchronize()
                        a_toks.clear()
                        a_toks.append(Int(tok1[0]))
                    else:
                        step_batch(ctx, e, apos, m)
                        head_batch(ctx, e, apos, m, sample, tok1, pred_h, a_toks)
                    var acc_n = 1
                    while acc_n < m:
                        if win[acc_n] != a_toks[acc_n - 1]:
                            break
                        acc_n += 1
                    dflash_inject_window(ctx, e, df.value(), apos, acc_n)
                    for j in range(acc_n):
                        if len(gen) >= n:
                            break
                        var tv = a_toks[j]
                        gen.append(tv)
                        print("{\"id\":" + String(id) + ",\"tok\":" + String(tv) + "}")
                        var hit = False
                        for s in stop:
                            if len(s) > 0 and len(s) <= len(gen):
                                var eq = True
                                for kk in range(len(s)):
                                    if gen[len(gen) - len(s) + kk] != s[kk]:
                                        eq = False
                                hit = hit or eq
                        if hit:
                            finish = "stop"
                            break
                    g = a_toks[acc_n - 1]
        else:
            for i in range(n):
                var pos = len(prompt) - 1 + i
                head(ctx, e, pos, -1, sample)
                ctx.enqueue_copy(dst_buf=tok1, src_buf=toks_d.create_sub_buffer[DType.int32](pos + 1, 1))
                if i + 1 < n:
                    step(ctx, e, pos + 1)
                ctx.synchronize()
                gen.append(Int(tok1[0]))
                print("{\"id\":" + String(id) + ",\"tok\":" + String(tok1[0]) + "}")
                var hit = False
                for s in stop:
                    if len(s) > 0 and len(s) <= len(gen):
                        var eq = True
                        for k in range(len(s)):
                            if gen[len(gen) - len(s) + k] != s[k]:
                                eq = False
                        hit = hit or eq
                if hit:
                    finish = "stop"
                    break
        ctx.synchronize()
        var dec = Float64(perf_counter_ns() - t1) / 1e9
        var ng = len(gen)
        print("{\"id\":" + String(id) + ",\"done\":true,\"n\":" + String(ng) + ",\"prefill_s\":" + String(Float64(t1 - t0) / 1e9)
            + ",\"decode_s\":" + String(dec) + ",\"tok_s\":" + String(Float64(ng - 1) / dec if ng > 1 else 0.0) + ",\"finish\":\"" + finish + "\"}")
        prev_seq.clear()
        for i in range(len(prompt)):
            prev_seq.append(prompt[i])
        for i in range(len(gen)):
            prev_seq.append(gen[i])
    _ = tok1.unsafe_ptr()


def main() raises:
    if getenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT", "") == "":
        _ = setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT", "85", False)
    var ctx = DeviceContext()
    var packdir = getenv("BARO_PACK", ".work/muse-glimmer-pack")
    var prompt = read_ids(getenv("BARO_PROMPT", "")) if getenv("BARO_PROMPT", "") != "" else List[Int]()
    var n_gen = Int(getenv("BARO_GEN", "64"))
    var force = List[Int]()
    if getenv("BARO_FORCE", "") != "":
        force = read_ids(getenv("BARO_FORCE", ""))
    var n_prompt = len(prompt)
    var serving = getenv("BARO_SERVE", "0") == "1"
    if not serving and (n_prompt == 0 or n_prompt + n_gen > TMAX):
        raise Error("prompt of " + String(n_prompt) + " ids + BARO_GEN " + String(n_gen) + " must fit TMAX " + String(TMAX))

    var off = Dict[String, Int]()
    var gts = Dict[String, Int]()
    var wbuf = load(ctx, packdir, off, gts)
    var base = Int(wbuf.unsafe_ptr())
    var layers = List[Layer]()
    for line in open(packdir + "/profile.txt", "r").read().splitlines():
        var p = line.split(" ")
        var pre = "blk." + String(p[1]) + "."
        var w = List[Int]()
        var gt = List[Int]()
        var names = materialize[NAMES]()
        for i in range(len(names)):
            var nm = pre + names[i] + ".weight"
            w.append(base + off[nm])
            gt.append(gts[nm])
        layers.append(Layer(String(p[2]) == "S", Int(String(p[3])), Int(String(p[4])), w^, gt^))
    if len(layers) != NL:
        raise Error("profile.txt has " + String(len(layers)) + " layers, profile.mojo " + String(NL))

    var act = ctx.enqueue_create_buffer[f32](ACT_N)
    var ks = ctx.enqueue_create_buffer[KVDT](TPAGES * NS_SLOTS * NKVH * KVPAGE * HD)
    var vs = ctx.enqueue_create_buffer[KVDT](TPAGES * NS_SLOTS * NKVH * KVPAGE * HD)
    var kf = ctx.enqueue_create_buffer[KVDT](TPAGES * NF_SLOTS * NKVH * KVPAGE * HD)
    var vf = ctx.enqueue_create_buffer[KVDT](TPAGES * NF_SLOTS * NKVH * KVPAGE * HD)
    var kss = ctx.enqueue_create_buffer[f32](NS_SLOTS * TMAX * NKVH)
    var vss = ctx.enqueue_create_buffer[f32](NS_SLOTS * TMAX * NKVH)
    var kfs = ctx.enqueue_create_buffer[f32](NF_SLOTS * TMAX * NKVH)
    var vfs = ctx.enqueue_create_buffer[f32](NF_SLOTS * TMAX * NKVH)
    var tab_h = ctx.enqueue_create_host_buffer[DType.int32](TPAGES)
    var tab_d = ctx.enqueue_create_buffer[DType.int32](TPAGES)
    var toks_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX)
    var toks_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    var pred_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX)
    var pred_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    var samp_tok_d = ctx.enqueue_create_buffer[DType.int32](1)
    var samp_prob_d = ctx.enqueue_create_buffer[f32](1)
    for i in range(TPAGES):
        tab_h[i] = Int32(i)
    for i in range(TMAX):
        toks_h[i] = Int32(prompt[i]) if i < n_prompt else 0
    ctx.enqueue_copy(dst_buf=tab_d, src_buf=tab_h)
    ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
    ctx.synchronize()

    var dflash_pack = getenv("BARO_DFLASH_PACK", ".work/muse-dflash2-pack")
    var spec_env = getenv("BARO_SPEC", "dflash2")
    var dflash_on = (spec_env == "dflash2" or spec_env == "1") and getenv("MUSE_DFLASH", "1") == "1" and dflash_pack != ""
    var dflash_taps = ctx.enqueue_create_buffer[f32](5 * DF_NB * H if dflash_on else 64)
    var df = Optional[DFlash]()
    if dflash_on:
        df = DFlash(ctx, dflash_pack, wbuf.copy(), off["token_embd.weight"], off["output.weight"],
            gts["output.weight"], gts["token_embd.weight"])
        print("muse-glimmer dflash2 on pack", dflash_pack, "NB", DF_NB)

    var e = Eng(layers^, base + off["token_embd.weight"], gts["token_embd.weight"],
        base + off["output_norm.weight"], base + off["output.weight"], gts["output.weight"],
        Int(act.unsafe_ptr()), Int(ks.unsafe_ptr()), Int(vs.unsafe_ptr()), Int(kf.unsafe_ptr()), Int(vf.unsafe_ptr()),
        Int(kss.unsafe_ptr()), Int(vss.unsafe_ptr()), Int(kfs.unsafe_ptr()), Int(vfs.unsafe_ptr()),
        Int(tab_d.unsafe_ptr()), Int(tab_h.unsafe_ptr()), Int(toks_d.unsafe_ptr()), Int(pred_d.unsafe_ptr()), n_prompt,
        Int(samp_tok_d.unsafe_ptr()), Int(samp_prob_d.unsafe_ptr()), dflash_on, dflash_taps^)
    print("muse-glimmer engine: H", H, "layers", NL, "TMAX", TMAX, "prompt", n_prompt, "gen", n_gen, "force", len(force), "dflash", dflash_on)

    if serving:
        serve(ctx, e, df, toks_h, toks_d, pred_h)
        _ = (wbuf.unsafe_ptr(), act.unsafe_ptr(), ks.unsafe_ptr(), vs.unsafe_ptr(), kf.unsafe_ptr(), vf.unsafe_ptr())
        _ = (kss.unsafe_ptr(), vss.unsafe_ptr(), kfs.unsafe_ptr(), vfs.unsafe_ptr())
        _ = (tab_d.unsafe_ptr(), toks_d.unsafe_ptr(), pred_d.unsafe_ptr(), tab_h.unsafe_ptr(), samp_tok_d.unsafe_ptr(), samp_prob_d.unsafe_ptr())
        return

    var t_pf = perf_counter_ns()
    if e.dflash_on:
        df.value().reset()
    prefill_prompt(ctx, e, df, n_prompt)
    ctx.synchronize()
    var t_gen = perf_counter_ns()
    if e.dflash_on:
        var tok1 = ctx.enqueue_create_host_buffer[DType.int32](1)
        var a_toks = List[Int]()
        head(ctx, e, n_prompt - 1, force[0] if len(force) > 0 else -1, default_sample_params())
        ctx.enqueue_copy(dst_buf=tok1, src_buf=toks_d.create_sub_buffer[DType.int32](n_prompt, 1))
        ctx.synchronize()
        toks_h[n_prompt] = tok1[0]
        pred_h[n_prompt] = tok1[0]
        var g = force[0] if len(force) > 0 else Int(tok1[0])
        var got = 1
        var rounds = 0
        var drafted = 0
        var accepted = 0
        var draft_ns = 0
        var verify_ns = 0
        var df_hist = List[Int](length=DF_NB, fill=0)
        while got < n_gen:
            var apos = n_prompt + got - 1
            var k = min(DF_NB - 1, n_gen - got)
            var win = List[Int]()
            win.append(g)
            var td0 = perf_counter_ns()
            if k > 0:
                df.value().draft(ctx, g, apos)
                var ids = df.value().walk()
                var nd = min(len(ids), k)
                for j in range(nd):
                    win.append(ids[j])
            var td1 = perf_counter_ns()
            draft_ns += Int(td1 - td0)
            drafted += len(win) - 1
            var m = len(win)
            if getenv("BARO_VERIFY_FORCEFEED", "0") == "1" and len(force) > 0:
                # Teacher-forced verify probe: feed ref tokens so head_batch logits are
                # conditioned on the correct prefix (isolates step_batch math vs plain step).
                for j in range(1, m):
                    if got - 1 + j < len(force):
                        win[j] = force[got - 1 + j]
            for j in range(m):
                toks_h[apos + j] = Int32(win[j])
            ctx.enqueue_copy(
                dst_buf=toks_d.create_sub_buffer[DType.int32](apos, m),
                src_buf=toks_h.create_sub_buffer[DType.int32](apos, m),
            )
            if m == 1:
                step(ctx, e, apos)
                head(ctx, e, apos, force[got] if got < len(force) else -1, default_sample_params())
                ctx.enqueue_copy(dst_buf=tok1, src_buf=toks_d.create_sub_buffer[DType.int32](apos + 1, 1))
                ctx.synchronize()
                a_toks.clear()
                a_toks.append(Int(tok1[0]))
            else:
                step_batch(ctx, e, apos, m)
                head_batch(ctx, e, apos, m, default_sample_params(), tok1, pred_h, a_toks)
            verify_ns += Int(perf_counter_ns() - td1)
            rounds += 1
            var acc_n = 1
            while acc_n < m:
                var want = force[got + acc_n - 1] if got + acc_n - 1 < len(force) else a_toks[acc_n - 1]
                if win[acc_n] != want:
                    break
                acc_n += 1
            if getenv("BARO_DF_TRACE", "0") == "1":
                var w1 = win[1] if m > 1 else -1
                var w2 = win[2] if m > 2 else -1
                var w3 = win[3] if m > 3 else -1
                var p0 = a_toks[0] if len(a_toks) > 0 else -1
                var p1 = a_toks[1] if len(a_toks) > 1 else -1
                var p2 = a_toks[2] if len(a_toks) > 2 else -1
                print("dftrace r", rounds, "apos", apos, "g", g, "win1", w1, "win2", w2, "win3", w3, "pred0", p0, "pred1", p1, "pred2", p2, "acc", acc_n)
            dflash_inject_window(ctx, e, df.value(), apos, acc_n)
            df_hist[acc_n - 1] += 1
            accepted += acc_n - 1
            for j in range(acc_n):
                if got < n_gen:
                    var tv = a_toks[j]
                    toks_h[n_prompt + got] = Int32(tv)
                    pred_h[n_prompt + got] = Int32(tv)
                    if got < len(force):
                        toks_h[n_prompt + got] = Int32(force[got])
                    got += 1
            g = force[got - 1] if got - 1 < len(force) else a_toks[acc_n - 1]
        ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
        ctx.enqueue_copy(dst_buf=pred_d, src_buf=pred_h)
        ctx.synchronize()
        print("dflash2 rounds:", rounds, "drafted:", drafted, "accepted:", accepted, "tok/round:", Float64(n_gen - 1) / Float64(max(rounds, 1)),
            "draft_s:", Float64(draft_ns) / 1e9, "verify_s:", Float64(verify_ns) / 1e9)
        var hl = String()
        for hi in range(DF_NB):
            hl += " " + String(df_hist[hi])
        print("dflash2 hist:", hl)
        if df.value().prof:
            print(df.value().prof_line())
    else:
        for i in range(n_gen):
            var pos = n_prompt - 1 + i
            head(ctx, e, pos, force[i] if i < len(force) else -1, default_sample_params())
            if i + 1 < n_gen:
                step(ctx, e, pos + 1)
    ctx.synchronize()
    var dt = Float64(perf_counter_ns() - t_gen) / 1e9
    print("prefill_s:", Float64(t_gen - t_pf) / 1e9, "(", n_prompt, "positions )")

    ctx.enqueue_copy(dst_buf=toks_h, src_buf=toks_d)
    ctx.enqueue_copy(dst_buf=pred_h, src_buf=pred_d)
    ctx.synchronize()
    var gs = String()
    var ps = String()
    var agree = 0
    for i in range(n_gen):
        gs += String(toks_h[n_prompt + i]) + " "
        ps += String(pred_h[n_prompt + i]) + " "
        if i < len(force) and Int(pred_h[n_prompt + i]) == force[i]:
            agree += 1
    print("generated:", gs)
    if len(force) > 0:
        print("predicted:", ps)
        print("forced agreement:", agree, "/", min(n_gen, len(force)))
    print("tok/s_gen:", Float64(n_gen) / dt, "(", n_gen, "steps,", dt, "s )")

    _ = (wbuf.unsafe_ptr(), act.unsafe_ptr(), ks.unsafe_ptr(), vs.unsafe_ptr(), kf.unsafe_ptr(), vf.unsafe_ptr())
    _ = (tab_d.unsafe_ptr(), toks_d.unsafe_ptr(), pred_d.unsafe_ptr(), tab_h.unsafe_ptr())
