from std.ffi import c_ssize_t, external_call
from std.math import ceildiv
from std.math import log, exp
from std.os import getenv, setenv
from std.os.path import getsize
from std.sys import has_accelerator, get_defined_int, size_of
from std.time import perf_counter_ns
from max.algorithm import parallelize
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from layout import TileTensor, TensorLayout, row_major
from attn import KVQ, KVT, KVPAGE, KVPAD
from slens_kernels import amar_rope_micro, amar_attn_micro, amar_micro_init, amar_rows_add_vec
from implants import Implants
from elementwise import amar_rmsnorm_cast, amar_rmsnorm_cast_steer, amar_scale_one, amar_tok_copy, amar_rmsnorm
from matmul_skinny import ROW_WAVES, ROW_THREADS
from tokenizer import Tokenizer
from minja import render_chat
from sample import amar_sample_row, amar_sample_row_masked, amar_topn_probs, SAMP_THREADS, SAMP_CAP
from wire import err_line
from serve_proto import SampleParams, is_cancel_line, idle_cancel_note, read_line, parse_request, default_sample_params, json_key, json_int, json_str, json_float, parse_schema_field, parse_reasoning_field, parse_tool_grammar_field
from semantic_latent import SemanticInput, load_semantic_input, DirectionalPins
from latent_mlp import LatentMLPAdapter
from grammar_rt import GrammarRuntime, compile_schema_matcher, reasoning_boundary_observe, compile_llama_tool_matcher, tool_trigger_feed, tool_fill_mask, tool_accept
from grammar.automaton import Bitset
from grammar.matcher import Matcher
from matmul_wmma_pipe import amar_matmul_wmma_pipe
from q4x_kernels import UP
from prefill_rows import pf_dequant_kq, pf_dequant_q8, pf_cast16, pf_qkv_split, pf_add, pf_act_mul, pf_head_rms
from gemv_kq import amar_gemv_kq, amar_gemv_kq_gateup, amar_gemv_kq_splitk, GT_Q4K, GT_Q6K
from moe import Q4K_BYTES, Q6K_BYTES
from spark_mega import amar_spark_mega, SM_OK, SM_G, SM_T, SM_LS
from spark_kernels import (
    amar_embed_lookup_f32, amar_gemv_q8, amar_argmax_part, amar_argmax_final, amar_rope_kv_append, amar_attn_decode_swa_gated, amar_rope_plain, amar_bias_add,
    amar_trace_sum, amar_attn_split_part, amar_attn_split_merge, amar_rope_qkv, att_span_len, ATT_NSMAX,
)
from profile import (
    H, FFN, VOCAB, N_LAYERS, NQH, NKVH, HD, NORM_EPS, NROT_FULL, BASE_FULL, NROT_SWA, BASE_SWA,
    SWA_WIN, SWA_PERIOD, SWA_FULL_PHASE, ROPE_NEOX, QKV_BIAS, HAS_GATE, QK_NORM, ATTN_SCALE,
    ACTIVATION_GELU, TMAX, ROPE_FREQS,
)
from gguf_reader import GGUFModel
from reflex import Reflex
from spark_feat import amar_rope_qkv_p, amar_attn_score_logits, amar_attn_score, amar_kv_gather, amar_kv_scatter, SCORE_BLOCK
from lora import LoraPack, lora_apply, lora_sites, lora_has_gu, parse_lora_req, lora_parse_env, LK_Q, LK_K, LK_V, LK_O, LK_UP, LK_DOWN, LK_GATE, LORA_MAX
from logit_shape import amar_logit_add, amar_logit_shape, ADD_THREADS
from samplers import ShapeState, shape_active, shape_armed, shape_word, dry_pairs, merge_pairs, token_has_breaker, SH_BIAS, SH_DRY, SH_SIGMA, SH_TYPICAL, SH_XTC, SH_DYN, DRY_CAP, BAN
from grammar.vocab import load_vocab
from std.memory import ArcPointer
from kv_evict import evict_policy, evict_name, evict_budget, evict_trigger, evict_select, EV_OFF


def ablate_project(ctx: DeviceContext, x_d: DeviceBuffer[f32], h: HostBuffer[f32], mut prev: List[Float32], lam: Float32, v: Pointer[Float32, _]) raises:
    """Applies dW = -lam v v^T W to the output y just added to X; prev becomes the new X."""
    ctx.enqueue_copy(dst_buf=h, src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
    ctx.synchronize()
    var p = h.unsafe_ptr()
    var d: Float32 = 0
    for j in range(H):
        d += v[j] * (p[j] - prev[j])
    for j in range(H):
        p[j] -= lam * v[j] * d
        prev[j] = p[j]
    ctx.enqueue_copy(dst_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False), src_buf=h)
    ctx.synchronize()


def load_steer(ctx: DeviceContext, sv_d: DeviceBuffer[f32], sv_h: HostBuffer[f32], path: String, layer: Int) raises:
    """sv_d = f32[N_LAYERS * H] from path (layer < 0), or zeros with row `layer` = f32[H] from path."""
    var b = open(path, "r").read_bytes()
    if len(b) != (N_LAYERS * H if layer < 0 else H) * 4:
        raise Error("steer file " + path + ": wrong size " + String(len(b)))
    if layer >= N_LAYERS:
        raise Error("steer_layer out of range")
    var dst = sv_h.unsafe_ptr().unsafe_bitcast[UInt8]()
    for j in range(N_LAYERS * H * 4):
        dst[j] = 0
    var o = 0 if layer < 0 else layer * H * 4
    for j in range(len(b)):
        dst[o + j] = b[j]
    ctx.enqueue_copy(dst_buf=sv_d, src_buf=sv_h)
    ctx.synchronize()


def load_steer_row(ctx: DeviceContext, sv_d: DeviceBuffer[f32], sv_h: HostBuffer[f32], path: String, layer: Int, row: Int, scale: Float32) raises:
    """sv_d = zeros with row `layer` = scale * (row `row` of the f32[*, H] bank at path)."""
    if layer < 0 or layer >= N_LAYERS or row < 0:
        raise Error("steer_layer / steer_row out of range")
    var f = open(path, "r")
    _ = f.seek(row * H * 4)
    var b = f.read_bytes(H * 4)
    if len(b) != H * 4:
        raise Error("steer_bank " + path + ": row " + String(row) + " past the end")
    var hb = sv_h.unsafe_ptr().unsafe_bitcast[UInt8]()
    for j in range(N_LAYERS * H * 4):
        hb[j] = 0
    for j in range(H * 4):  # copy by index: a pointer taken from `b` would not keep it alive past its last named use
        hb[layer * H * 4 + j] = b[j]
    var dst = sv_h.unsafe_ptr()
    for j in range(H):
        dst[layer * H + j] = dst[layer * H + j] * scale
    ctx.enqueue_copy(dst_buf=sv_d, src_buf=sv_h)
    ctx.synchronize()


comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime f16 = DType.float16
comptime QDIM = NQH * HD
comptime KVDIM = NKVH * HD
comptime QKV = QDIM + 2 * KVDIM
comptime KVHSTR = KVPAGE * HD + KVPAD
comptime TPAGES = TMAX // KVPAGE
comptime KVPOOL = TPAGES * N_LAYERS * NKVH * KVHSTR
# Per-layer pack order: attn_norm, attn_qkv, [attn_qkv_bias], [attn_gate], attn_output,
# ffn_norm, ffn_gate, ffn_up, ffn_down -- the two bracketed tensors are present only when
# the model's recipe calls for them (spark2_5 has the gate, none of the others do).
comptime OFF_QKV_BIAS = 2 if QKV_BIAS else -1
comptime QKV_S = get_defined_int["BARO_SP_QKV_S", 4]()
comptime O_S = get_defined_int["BARO_SP_O_S", 1]()
comptime DOWN_S = get_defined_int["BARO_SP_DOWN_S", 1]()
comptime HEAD_S = get_defined_int["BARO_SP_HEAD_S", 1]()
comptime GATE_BASE = 2 + (1 if QKV_BIAS else 0)
comptime OFF_GATE = GATE_BASE if HAS_GATE else -1
comptime OFF_O = GATE_BASE + (1 if HAS_GATE else 0)
comptime OFF_FFN_NORM = OFF_O + 1
comptime OFF_FFN_GATE = OFF_O + 2
comptime OFF_FFN_UP = OFF_O + 3
comptime OFF_DOWN = OFF_O + 4
comptime OFF_QN = OFF_O + 5 if QK_NORM else -1  # qwen3 attn_q_norm / attn_k_norm gains [HD], last in the layer
comptime OFF_KN = OFF_O + 6 if QK_NORM else -1
comptime LSTRIDE = OFF_O + 5 + (2 if QK_NORM else 0)
comptime QKN_MUTANT = get_defined_int["BARO_QKN_MUTANT", 0]() == 1  # gate mutant: skip the q/k norm, keep the layout
# -D BARO_TRACE_SUM=1 (diagnostic build, bench/p4-trace-soak.sh): one FNV checksum per
# (position, layer, stage) written on the device with no host sync, dumped per request to
# BARO_TRACE_SUM_DIR. Stages per layer: 0 = QKV after bias, 1 = residual after attention,
# 2 = residual after FFN; the last slot of a position is the logits row. Two runs of the same
# prompt must produce the same table, and the first differing cell names the kernel group
# that produced a transient wrong value. Off (the default) compiles to nothing.
comptime TRACE_SUM = get_defined_int["BARO_TRACE_SUM", 0]() == 1
comptime ADT = DType.bfloat16 if get_defined_int["BARO_ACT_BF16", 0]() == 1 else DType.float32
comptime IMP_MUTANT = get_defined_int["BARO_IMP_MUTANT", 0]() == 1  # gate mutant: implants run one layer early
comptime TRACE_STRIDE = 3 * N_LAYERS + 1

comptime x_l = row_major[1, H]()
comptime xb_l = row_major[1, H]()
comptime h_l = row_major[H]()
comptime hf_l = row_major[1, H]()
comptime toks_l = row_major[TMAX]()
comptime emb_l = row_major[VOCAB, H]()
comptime qkv1_l = row_major[QKV]()
comptime h1_l = row_major[H]()
comptime ffn1_l = row_major[FFN]()
comptime v1_l = row_major[VOCAB]()
comptime dummy_l = row_major[1]()
comptime aob2_l = row_major[NQH, HD]()
comptime q_l = row_major[NQH, HD]()
comptime kv_l = row_major[NKVH, HD]()
comptime cache_l = row_major[KVPOOL]()
comptime aob_l = row_major[1, QDIM]()
comptime gate_l = row_major[NQH]()
comptime p_h_l = row_major[1, 1, H]()
comptime fgb_l = row_major[1, FFN]()
comptime AM_NB = 128
comptime amv_l = row_major[AM_NB]()

comptime q_qkv = row_major[QKV, H]()
comptime s_qkv = row_major[QKV, H // 32]()
comptime q_gate = row_major[NQH, H]()
comptime s_gate = row_major[NQH, H // 32]()
comptime q_o = row_major[H, QDIM]()
comptime s_o = row_major[H, QDIM // 32]()
comptime q_ffn = row_major[FFN, H]()
comptime s_ffn = row_major[FFN, H // 32]()
comptime q_down = row_major[H, FFN]()
comptime s_down = row_major[H, FFN // 32]()
comptime q_out = row_major[VOCAB, H]()
comptime s_out = row_major[VOCAB, H // 32]()

# Batched prefill (wavegroup's T-row forward): PT prompt rows per chunk, GEMMs on f16-dequantised weights.
# Needs -D WMMA_TB=1 -D WMMA_C_F16=0 (B as stored [N, K], f32 C). BARO_PREFILL_ROWS=0 keeps token-by-token prefill.
comptime PT = 128
comptime px_l = row_major[PT, H]()
comptime PTS = 1024  # rows of the steer lens arena (B micro-sequences of T tokens)
comptime px2_l = row_major[PTS, H]()
comptime pq_l = row_major[PT * NQH, HD]()
comptime pkv_l = row_major[PT * NKVH, HD]()
comptime pg_l = row_major[PT * NQH]()
comptime PF_K = max(H, max(QDIM, FFN))
comptime PF_N = max(QKV, max(FFN, H))
comptime PF_WS = max(QKV * H, max(FFN * H, H * QDIM))
comptime k_emb_p = amar_embed_lookup_f32[type_of(emb_l), type_of(px_l), type_of(toks_l)]
comptime k_rms_p = amar_rmsnorm_cast[type_of(px_l), type_of(h_l), type_of(px_l), ADT]
comptime sv_l = row_major[N_LAYERS * H]()
comptime k_rms_s = amar_rmsnorm_cast[type_of(px2_l), type_of(h_l), type_of(px2_l), ADT]
comptime k_emb_s = amar_embed_lookup_f32[type_of(emb_l), type_of(px2_l), type_of(toks_l)]
comptime k_rms_p_steer = amar_rmsnorm_cast_steer[type_of(px_l), type_of(h_l), type_of(px_l), type_of(sv_l), ADT]
comptime YARN_ON = get_defined_int["BARO_YARN", 1]() == 1  # -D BARO_YARN=0 compiles the YaRN table and poff paths out
comptime k_rope_full_p = amar_rope_plain[NROT_FULL, type_of(pq_l), NEOX=ROPE_NEOX, FF=ROPE_FREQS, YARN=YARN_ON]
comptime k_rope_swa_p = amar_rope_plain[NROT_SWA, type_of(pq_l), NEOX=ROPE_NEOX]
comptime k_kv_full_p = amar_rope_kv_append[NROT_FULL, N_LAYERS, type_of(cache_l), type_of(pkv_l), HD, NKVH, NEOX=ROPE_NEOX, FF=ROPE_FREQS, YARN=YARN_ON]
comptime k_kv_swa_p = amar_rope_kv_append[NROT_SWA, N_LAYERS, type_of(cache_l), type_of(pkv_l), HD, NKVH, NEOX=ROPE_NEOX]
comptime k_att_p = amar_attn_decode_swa_gated[type_of(pq_l), type_of(cache_l), type_of(pg_l), type_of(pq_l), N_LAYERS, HD, NQH, NKVH, HAS_GATE=HAS_GATE, ODT=ADT]

comptime k_emb = amar_embed_lookup_f32[type_of(emb_l), type_of(x_l), type_of(toks_l)]
comptime k_rms = amar_rmsnorm_cast[type_of(x_l), type_of(h_l), type_of(xb_l), ADT]
comptime k_rms_steer = amar_rmsnorm_cast_steer[type_of(x_l), type_of(h_l), type_of(xb_l), type_of(sv_l), ADT]
comptime k_rms_f32 = amar_rmsnorm[type_of(x_l), type_of(h_l), type_of(hf_l)]
comptime k_bias = amar_bias_add[type_of(qkv1_l), type_of(qkv1_l)]
comptime k_rope_full = amar_rope_plain[NROT_FULL, type_of(q_l), NEOX=ROPE_NEOX, FF=ROPE_FREQS, YARN=YARN_ON]
comptime k_rope_swa = amar_rope_plain[NROT_SWA, type_of(q_l), NEOX=ROPE_NEOX]
comptime k_kv_full = amar_rope_kv_append[NROT_FULL, N_LAYERS, type_of(cache_l), type_of(kv_l), HD, NKVH, NEOX=ROPE_NEOX, FF=ROPE_FREQS, YARN=YARN_ON]
comptime k_kv_swa = amar_rope_kv_append[NROT_SWA, N_LAYERS, type_of(cache_l), type_of(kv_l), HD, NKVH, NEOX=ROPE_NEOX]
comptime k_rqkv_full = amar_rope_qkv_p[NROT_FULL, N_LAYERS, type_of(q_l), type_of(cache_l), type_of(kv_l), HD, NQH, NKVH, NEOX=ROPE_NEOX, FF=ROPE_FREQS, YARN=YARN_ON]
comptime k_rqkv_swa = amar_rope_qkv_p[NROT_SWA, N_LAYERS, type_of(q_l), type_of(cache_l), type_of(kv_l), HD, NQH, NKVH, NEOX=ROPE_NEOX]
comptime k_att = amar_attn_decode_swa_gated[type_of(q_l), type_of(cache_l), type_of(gate_l), type_of(aob2_l), N_LAYERS, HD, NQH, NKVH, HAS_GATE=HAS_GATE, ODT=ADT]
comptime k_att_sp = amar_attn_split_part[type_of(q_l), type_of(cache_l), N_LAYERS, HD, NQH, NKVH]
comptime k_att_mg = amar_attn_split_merge[type_of(gate_l), type_of(aob2_l), HD, HAS_GATE=HAS_GATE, ODT=ADT]
comptime k_argmax = amar_argmax_part[AM_NB, type_of(v1_l), type_of(amv_l), type_of(amv_l)]
comptime k_argmax_final = amar_argmax_final[AM_NB, type_of(amv_l), type_of(amv_l), type_of(toks_l)]
# Item 2, briefs/2026-09-16-sampling-all-models-lane.md: amar_sample_row at
# this profile's VOCAB, instantiated the same way registry.mojo's
# sample_row_1 already is for the dense/MoE engine. samp_x_l is a 2-D
# [1, VOCAB] view of the same v1_l-shaped logits_d buffer the argmax path
# reads (sample_row_body requires X.flat_rank == 2); samp_o_l is the
# 1-element scratch the token id and its probability land in before
# amar_tok_copy moves the id into Toks, the same indirection registry.mojo
# uses via amar_tok_copy for the megakernel window.
comptime samp_x_l = row_major[1, VOCAB]()
comptime samp_o_l = row_major[1]()
comptime k_sample = amar_sample_row[type_of(samp_x_l), type_of(samp_o_l), type_of(samp_o_l)]
comptime k_sample_masked = amar_sample_row_masked[type_of(samp_x_l), type_of(samp_o_l), type_of(samp_o_l)]
comptime k_tokcp = amar_tok_copy[type_of(samp_o_l), type_of(toks_l)]
comptime shape_ids_l = row_major[SAMP_CAP]()
comptime shape_n_l = row_major[1]()
comptime shape_s_l = row_major[8]()
comptime k_logit_add = amar_logit_add[type_of(samp_x_l), type_of(shape_ids_l), type_of(shape_ids_l), type_of(shape_n_l)]
comptime k_logit_shape = amar_logit_shape[type_of(samp_x_l), type_of(shape_s_l)]
comptime NTOPLP = 20
comptime topn_l = row_major[1, NTOPLP]()
comptime k_topn = amar_topn_probs[type_of(samp_x_l), type_of(topn_l), type_of(topn_l)]


def wq[LT: TensorLayout](ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], o: Int, n: Int, lt: LT) -> TileTensor[DType.int8, LT, MutAnyOrigin]:
    var b = DeviceBuffer[DType.int8](ctx, (wbuf.unsafe_ptr() + o).unsafe_bitcast[Scalar[DType.int8]](), n, owning=False)
    return rebind[TileTensor[DType.int8, LT, MutAnyOrigin]](TileTensor(b, lt))


def ws[LT: TensorLayout](ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], o: Int, n: Int, lt: LT) -> TileTensor[DType.float16, LT, MutAnyOrigin]:
    var b = DeviceBuffer[DType.float16](ctx, (wbuf.unsafe_ptr() + o + n).unsafe_bitcast[Scalar[DType.float16]](), n // 32, owning=False)
    return rebind[TileTensor[DType.float16, LT, MutAnyOrigin]](TileTensor(b, lt))


def wf[LT: TensorLayout](ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], o: Int, n: Int, lt: LT) -> TileTensor[f32, LT, MutAnyOrigin]:
    var b = DeviceBuffer[f32](ctx, (wbuf.unsafe_ptr() + o).unsafe_bitcast[Scalar[f32]](), n, owning=False)
    return rebind[TileTensor[f32, LT, MutAnyOrigin]](TileTensor(b, lt))


def sub_f32[LT: TensorLayout](ctx: DeviceContext, b: DeviceBuffer[f32], o: Int, n: Int, lt: LT) -> TileTensor[f32, LT, MutAnyOrigin]:
    var v = DeviceBuffer[f32](ctx, b.unsafe_ptr() + o, n, owning=False)
    return rebind[TileTensor[f32, LT, MutAnyOrigin]](TileTensor(v, lt))


def kq_code(s: String) raises -> Int:
    if s == "q4k":
        return GT_Q4K
    if s == "q6k":
        return GT_Q6K
    raise Error("bad dtype " + s)


def kq_bytes(t: Int, n: Int) -> Int:
    return n // 256 * (Q4K_BYTES if t == GT_Q4K else Q6K_BYTES)


# kq holds (type A, type B, elements of the A rows) per index entry, 0 for f32 / q8; a dense pack from
# tools/engine-pack.py --dense writes Q4_K / Q6_K matrices as "q4k", "q6k" or "q4k/q6k/<A elements>".
def load_pack(ctx: DeviceContext, packdir: String, mut off: List[Int], mut kq: List[Int]) raises -> DeviceBuffer[DType.uint8]:
    var total = 0
    var n_kq = 0
    var n_q8 = 0
    with open(packdir + "/index.txt", "r") as f:
        for line in f.read().splitlines():
            var parts = line.split(" ")
            if len(parts) < 4:
                continue
            var n = Int(parts[3])
            var dt = String(parts[1])
            off.append(Int(parts[2]))
            var ta = 0
            var tb = 0
            var ea = 0
            if dt == "f32":
                total += n * 4
            elif dt == "q8":
                total += n + (n // 32) * 2
            else:
                var kp = dt.split("/")
                ta = kq_code(String(kp[0]))
                tb = ta
                ea = n
                if len(kp) == 3:
                    tb = kq_code(String(kp[1]))
                    ea = Int(String(kp[2]))
                elif len(kp) != 1:
                    raise Error("bad dtype " + dt)
                total += kq_bytes(ta, ea) + kq_bytes(tb, n - ea)
            kq.append(ta)
            kq.append(tb)
            kq.append(ea)
            if ta != 0:
                n_kq += 1
            elif dt == "q8":
                n_q8 += 1
    var wbuf = ctx.enqueue_create_buffer[DType.uint8](total)
    comptime CHUNK = 1 << 28
    comptime RSPLIT = 4
    var stage0 = ctx.enqueue_create_host_buffer[DType.uint8](CHUNK)
    var stage1 = ctx.enqueue_create_host_buffer[DType.uint8](CHUNK)
    ctx.synchronize()
    var t_load = perf_counter_ns()
    with open(packdir + "/pack.bin", "r") as f:
        var fd = f._get_raw_fd()
        var done = 0
        var flip = False
        while done < total:
            var want = min(CHUNK, total - done)
            var stage = stage1 if flip else stage0
            var sptr = stage.unsafe_ptr()
            var rerr = List[Int64](unsafe_uninit_length=RSPLIT)
            var rerr_ptr = rerr.unsafe_ptr()
            def rchunk(t: Int) {imm fd, imm want, imm done, imm sptr, imm rerr_ptr}:
                var lo = want * t // RSPLIT
                var hi = want * (t + 1) // RSPLIT
                var got = lo
                while got < hi:
                    var n = external_call["pread", c_ssize_t](fd, sptr.unsafe_offset(got), hi - got, Int64(done + got))
                    if n <= 0:
                        rerr_ptr[t] = 1
                        return
                    got += Int(n)
                rerr_ptr[t] = 0
            parallelize(rchunk, RSPLIT)
            for t in range(RSPLIT):
                if rerr[t] != 0:
                    raise Error("short read")
            ctx.synchronize()
            var dslice = DeviceBuffer[DType.uint8](ctx, wbuf.unsafe_ptr() + done, want, owning=False)
            var hslice = stage.create_sub_buffer[DType.uint8](0, want) if want != CHUNK else stage
            ctx.enqueue_copy(dst_buf=dslice, src_buf=hslice)
            done += want
            flip = not flip
    ctx.synchronize()
    print("pack loaded", total, "bytes in", Float64(perf_counter_ns() - t_load) / 1e9, "s", " matrices: q8", n_q8, "kquant", n_kq, " act:", ADT)
    print("spark knobs: QKV_S", QKV_S, "O_S", O_S, "DOWN_S", DOWN_S, "HEAD_S", HEAD_S)
    return wbuf^


def gemv[
    EPI: Int, AL: TensorLayout, QL: TensorLayout, SL: TensorLayout, CL: TensorLayout, BL: TensorLayout, S: Int = 1
](
    ctx: DeviceContext, A: TileTensor[ADT, AL, MutAnyOrigin], wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], e: Int,
    n: Int, k: Int, ql: QL, sl: SL, C: TileTensor[f32, CL, MutAnyOrigin], Ob: TileTensor[ADT, BL, MutAnyOrigin],
) raises:
    var g = ceildiv(n, ROW_WAVES)
    var ta = kq[3 * e]
    var tb = kq[3 * e + 1]
    if ta == 0:
        ctx.enqueue_function[amar_gemv_q8[EPI, AL, QL, SL, CL, BL, ADT]](A, wq(ctx, wbuf, off[e], n * k, ql), ws(ctx, wbuf, off[e], n * k, sl), C, Ob, Int32(n), Int32(k), grid_dim=g, block_dim=ROW_THREADS)
        return
    var w = wbuf.unsafe_ptr().unsafe_offset(off[e])
    var split = Int32(kq[3 * e + 2] // k)
    var offb = Int32(kq_bytes(ta, kq[3 * e + 2]))
    comptime if S > 1:
        var gs = ceildiv(n * S, ROW_WAVES)
        if ta == GT_Q4K and tb == GT_Q4K:
            ctx.enqueue_function[amar_gemv_kq_splitk[GT_Q4K, GT_Q4K, S, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=gs, block_dim=ROW_THREADS)
            return
        if ta == GT_Q4K and tb == GT_Q6K:
            ctx.enqueue_function[amar_gemv_kq_splitk[GT_Q4K, GT_Q6K, S, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=gs, block_dim=ROW_THREADS)
            return
        if ta == GT_Q6K and tb == GT_Q6K:
            ctx.enqueue_function[amar_gemv_kq_splitk[GT_Q6K, GT_Q6K, S, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=gs, block_dim=ROW_THREADS)
            return
    if ta == GT_Q4K and tb == GT_Q4K:
        ctx.enqueue_function[amar_gemv_kq[GT_Q4K, GT_Q4K, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=g, block_dim=ROW_THREADS)
    elif ta == GT_Q6K and tb == GT_Q6K:
        ctx.enqueue_function[amar_gemv_kq[GT_Q6K, GT_Q6K, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=g, block_dim=ROW_THREADS)
    elif ta == GT_Q4K and tb == GT_Q6K:
        ctx.enqueue_function[amar_gemv_kq[GT_Q4K, GT_Q6K, EPI, AL, CL, BL, ADT]](A, w, C, Ob, Int32(n), Int32(k), split, offb, grid_dim=g, block_dim=ROW_THREADS)
    else:
        raise Error("unsupported K-quant pair " + String(ta) + "/" + String(tb) + " at index entry " + String(e))


def gateup[AL: TensorLayout, BL: TensorLayout](
    ctx: DeviceContext, A: TileTensor[ADT, AL, MutAnyOrigin], wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], eg: Int, eu: Int,
    n: Int, k: Int, Ob: TileTensor[ADT, BL, MutAnyOrigin],
) raises -> Bool:
    """FFN gate and up as one fused K-quant GEMV when both are one plain Q4_K or Q6_K matrix; False leaves it to the two-GEMV path."""
    var t = kq[3 * eg]
    if t != kq[3 * eg + 1] or t != kq[3 * eu] or t != kq[3 * eu + 1] or (t != GT_Q4K and t != GT_Q6K):
        return False
    var wg = wbuf.unsafe_ptr().unsafe_offset(off[eg])
    var wu = wbuf.unsafe_ptr().unsafe_offset(off[eu])
    var g = ceildiv(n, ROW_WAVES)
    if t == GT_Q4K:
        ctx.enqueue_function[amar_gemv_kq_gateup[GT_Q4K, ACTIVATION_GELU, AL, BL, ADT]](A, wg, wu, Ob, Int32(n), Int32(k), grid_dim=g, block_dim=ROW_THREADS)
    else:
        ctx.enqueue_function[amar_gemv_kq_gateup[GT_Q6K, ACTIVATION_GELU, AL, BL, ADT]](A, wg, wu, Ob, Int32(n), Int32(k), grid_dim=g, block_dim=ROW_THREADS)
    return True


def pf_linear[N: Int, K: Int, M: Int = PT](
    ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], e: Int, a: Int, T: Int, c: Int, x16: Int, wsc: Int,
) raises:
    """c[PT, N] (f32) = rows a[T, K] (ADT) times pack matrix e^T: cast rows to f16, dequantise e into the f16 scratch, WMMA GEMM."""
    var ws = Pointer[Float16, MutAnyOrigin](unsafe_from_address=wsc)
    ctx.enqueue_function[pf_cast16[ADT]](Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=a), Pointer[Float16, MutAnyOrigin](unsafe_from_address=x16),
        Int32(T * K), grid_dim=ceildiv(T * K, 256), block_dim=256)
    var ta = kq[3 * e]
    var tb = kq[3 * e + 1]
    var w = Int(wbuf.unsafe_ptr()) + off[e]
    if ta == 0:
        ctx.enqueue_function[pf_dequant_q8](Pointer[Int8, MutAnyOrigin](unsafe_from_address=w), Pointer[Float16, MutAnyOrigin](unsafe_from_address=w + N * K),
            ws, Int32(N * K), grid_dim=ceildiv(N * K, 256), block_dim=256)
    else:
        var split = kq[3 * e + 2] // K
        for part in range(2):
            var t = ta if part == 0 else tb
            var rows = split if part == 0 else N - split
            if rows == 0:
                continue
            var wp = UP(unsafe_from_address=w + (0 if part == 0 else kq_bytes(ta, kq[3 * e + 2])))
            var o = Pointer[Float16, MutAnyOrigin](unsafe_from_address=wsc + (0 if part == 0 else split * K * 2))
            if t == GT_Q4K:
                ctx.enqueue_function[pf_dequant_kq[GT_Q4K]](wp, o, Int32(rows), Int32(K), grid_dim=ceildiv(rows * K // 16, 256), block_dim=256)
            elif t == GT_Q6K:
                ctx.enqueue_function[pf_dequant_kq[GT_Q6K]](wp, o, Int32(rows), Int32(K), grid_dim=ceildiv(rows * K // 16, 256), block_dim=256)
            else:
                raise Error("prefill: unsupported K-quant " + String(t) + " at index entry " + String(e))
    comptime B128 = ceildiv(N, 128) * ceildiv(M, 128)
    comptime WM = 4 if B128 >= 64 else 2
    comptime WN = 4 if 64 <= B128 < 512 else 2
    comptime TN = 4 if B128 >= 512 else 2
    comptime assert N % (WN * TN * 16) == 0, "prefill GEMM: N must be a multiple of the WMMA tile (a narrow output takes the GEMV)"
    var A = TileTensor(DeviceBuffer[f16](ctx, Pointer[Float16, MutAnyOrigin](unsafe_from_address=x16), M * K, owning=False), row_major[M, K]())
    var Bm = TileTensor(DeviceBuffer[f16](ctx, ws, N * K, owning=False), row_major[N, K]())
    var C = TileTensor(DeviceBuffer[f32](ctx, Pointer[Float32, MutAnyOrigin](unsafe_from_address=c), M * N, owning=False), row_major[M, N]())
    ctx.enqueue_function[amar_matmul_wmma_pipe[type_of(A).LayoutType, type_of(Bm).LayoutType, type_of(C).LayoutType, WM, WN, 2, TN, TB_=1, CF16=0]](
        A, Bm, C, Int32(M), Int32(N), Int32(K), grid_dim=(ceildiv(N, WN * TN * 16), ceildiv(M, WM * 2 * 16)), block_dim=WM * WN * 32)


comptime P = Pointer[Float32, MutAnyOrigin]


def rope_ff(wbuf: DeviceBuffer[DType.uint8], off: List[Int]) -> P:
    """rope_freqs on the device (the pack's last entry) when the profile has it, else any valid address (unused)."""
    comptime if ROPE_FREQS:
        return P(unsafe_from_address=Int(wbuf.unsafe_ptr()) + off[3 + LSTRIDE * N_LAYERS])
    return P(unsafe_from_address=Int(wbuf.unsafe_ptr()))


def yarn_table(ctx: DeviceContext, ffp: P, factor: Float64, orig_ctx: Int) raises -> DeviceBuffer[f32]:
    """f32[NROT_FULL // 2 + 1] for the full-rope kernels: per pair the rope_freqs divisor (1.0 when the profile has none)
    divided by the YaRN blend of llama.cpp's rope_yarn (ggml-cpu/ops.cpp: ramp between the correction dims for beta_fast 32
    and beta_slow 1, freq_scale 1 / factor, ext_factor 1), then the magnitude 1 + 0.1 ln(factor) in the last slot."""
    comptime NP = NROT_FULL // 2
    var tab = ctx.enqueue_create_host_buffer[f32](NP + 1)
    for j in range(NP):
        tab[j] = 1.0
    comptime if ROPE_FREQS:
        var ffh = ctx.enqueue_create_host_buffer[f32](NP)
        ctx.enqueue_copy(dst_buf=ffh, src_buf=DeviceBuffer[f32](ctx, ffp, NP, owning=False))
        ctx.synchronize()
        for j in range(NP):
            tab[j] = ffh[j]
    tab[NP] = 1.0
    if factor != 1.0:
        var base = Float64(BASE_FULL)
        var two_pi = 6.283185307179586
        var lo = Float64(0)
        var hi = Float64(NROT_FULL - 1)
        var d0 = Float64(NROT_FULL) * log(Float64(orig_ctx) / (32.0 * two_pi)) / (2.0 * log(base))
        var d1 = Float64(NROT_FULL) * log(Float64(orig_ctx) / (1.0 * two_pi)) / (2.0 * log(base))
        lo = max(0.0, Float64(Int(d0)) if d0 >= 0 else Float64(Int(d0) - 1))
        var c1 = Float64(Int(d1)) if Float64(Int(d1)) >= d1 else Float64(Int(d1) + 1)
        hi = min(Float64(NROT_FULL - 1), c1)
        var fs = 1.0 / factor
        for j in range(NP):
            var y = (Float64(j) - lo) / max(0.001, hi - lo)
            var ramp = 1.0 - min(1.0, max(0.0, y))
            var m = fs * (1.0 - ramp) + ramp
            tab[j] = Float32(Float64(tab[j]) / m)
        tab[NP] = Float32(1.0 + 0.1 * log(factor))
    var d = ctx.enqueue_create_buffer[f32](NP + 1)
    ctx.enqueue_copy(dst_buf=d, src_buf=tab)
    ctx.synchronize()
    return d^


def yarn_params(packdir: String, mut factor: Float64, mut orig: Int) raises:
    """YaRN factor and original context: BARO_YARN_FACTOR / BARO_YARN_ORIG_CTX, else the rope.scaling.* keys of the GGUF the
    pack was built from (tokenizer-meta.json source_gguf), else factor 1.0 (plain rope, today's behaviour)."""
    factor = 1.0
    orig = 0
    var ef = getenv("BARO_YARN_FACTOR", "")
    var eo = getenv("BARO_YARN_ORIG_CTX", "")
    var g_factor: Float64 = 1.0
    var g_orig = 0
    try:
        var meta = open(packdir + "/tokenizer-meta.json", "r").read()
        var i = json_key(meta, "source_gguf")
        var sp = String("")
        if i >= 0 and json_str(meta, i, sp):
            var g = GGUFModel(sp)
            var g_ctx = g.akv_int("context_length", 0)
            if g.strings.get(g.arch + ".rope.scaling.type", "") == "yarn":
                g_factor = g.akv_float("rope.scaling.factor", 1.0)
                g_orig = g.akv_int("rope.scaling.original_context_length", g_ctx)
    except:
        pass
    if ef != "":
        factor = Float64(ef)
        orig = Int(eo) if eo != "" else g_orig
        if orig <= 0:
            raise Error("BARO_YARN_FACTOR needs BARO_YARN_ORIG_CTX (the pack's source GGUF declares none)")
    elif g_factor != 1.0:
        factor = g_factor
        orig = Int(eo) if eo != "" else g_orig
    if factor < 1.0:
        raise Error("YaRN factor " + String(factor) + " < 1: only context extension is supported")
    if factor != 1.0 and (SWA_WIN > 0 or orig <= 0):
        raise Error("YaRN needs a full-attention profile and an original context (SWA_WIN " + String(SWA_WIN) + ", orig " + String(orig) + ")")


def spark_refusals(line: String) -> String:
    """A request key of the features lane that this engine does not implement is refused by name (never silently ignored)."""
    var keys: List[String] = [
        "psv_scale", "psv_seed", "dola_layer", "dola_alpha", "dola_beta", "regex", "think_budget", "think_entropy", "think_entropy_run",
    ]
    var b = line.as_bytes()
    for k in keys:
        var i = json_key(line, k)
        if i < 0 or i >= len(b) or b[i] == 110:
            continue
        var v = 0
        if k == "dola_layer" and json_int(line, i, v) and v == -1:
            continue
        return k + " is not implemented by the spark engine (serve/spark.mojo); the dense engine serve/engine.mojo has dola, none of the regex, think or psv keys run here"
    return String("")


def shape_step(
    ctx: DeviceContext, mut shp: ShapeState, sm: SampleParams, toks_d: DeviceBuffer[DType.int32], logits_d: DeviceBuffer[f32], pos: Int, tpos: Int, packdir: String,
) raises:
    """Logit shaping of the row that predicts slot pos + 1 (serve/window.mojo shape_step for one row): the merged logit_bias and DRY
    list is added to the row, then the stage kernel (top_n_sigma, typical_p, XTC, dynatemp). DRY reads the token slots 0..pos."""
    var X = TileTensor(logits_d, samp_x_l)
    if not shp.ids_d:
        shp.ids_d = ctx.enqueue_create_buffer[DType.int32](SAMP_CAP)
        shp.vals_d = ctx.enqueue_create_buffer[DType.float32](SAMP_CAP)
        shp.npair_d = ctx.enqueue_create_buffer[DType.int32](1)
        shp.s_d = ctx.enqueue_create_buffer[DType.float32](8)
        shp.ids_h = ctx.enqueue_create_host_buffer[DType.int32](SAMP_CAP)
        shp.vals_h = ctx.enqueue_create_host_buffer[DType.float32](SAMP_CAP)
        shp.npair_h = ctx.enqueue_create_host_buffer[DType.int32](1)
        shp.tok_h = ctx.enqueue_create_host_buffer[DType.int32](DRY_CAP)
        ctx.synchronize()
    var armed = shape_armed(sm)
    var dry_on = (armed & SH_DRY) != 0
    var has_pairs = (armed & (SH_BIAS | SH_DRY)) != 0
    if has_pairs and (dry_on or not shp.primed):
        var dids = List[Int]()
        var dvals = List[Float32]()
        if dry_on:
            var end = pos + 1
            var from_pos = shp.hist_end
            if from_pos <= 0 or from_pos > end or end - from_pos > DRY_CAP:
                from_pos = max(0, end - DRY_CAP)
                shp.hist = List[Int]()
            var cnt = end - from_pos
            if cnt > 0:
                ctx.enqueue_copy(
                    dst_buf=shp.tok_h.value().create_sub_buffer[DType.int32](0, cnt),
                    src_buf=DeviceBuffer[DType.int32](ctx, toks_d.unsafe_ptr().unsafe_offset(from_pos), cnt, owning=False),
                )
                ctx.synchronize()
                for i in range(cnt):
                    shp.hist.append(Int(shp.tok_h.value()[i]))
                shp.hist_end = end
            if len(shp.hist) > DRY_CAP:
                var tail = List[Int](capacity=DRY_CAP)
                for i in range(len(shp.hist) - DRY_CAP, len(shp.hist)):
                    tail.append(shp.hist[i])
                shp.hist = tail^
            var win = DRY_CAP if sm.dry_penalty_last_n < 0 else min(sm.dry_penalty_last_n, DRY_CAP)
            var lo = max(0, len(shp.hist) - win)
            var wh = List[Int](capacity=len(shp.hist) - lo)
            var wb = List[Bool](capacity=len(shp.hist) - lo)
            if len(sm.dry_breakers) > 0 and not shp.vocab:
                shp.vocab = Optional(ArcPointer(load_vocab(packdir)))
            for i in range(lo, len(shp.hist)):
                var t = shp.hist[i]
                wh.append(t)
                var is_b = False
                if len(sm.dry_breakers) > 0:
                    if t in shp.brk:
                        is_b = shp.brk[t]
                    else:
                        ref tbs = shp.vocab.value()[].token_bytes
                        is_b = t < len(tbs) and token_has_breaker(tbs[t], sm.dry_breakers)
                        shp.brk[t] = is_b
                wb.append(is_b)
            dry_pairs(wh, wb, sm, dids, dvals)
        var ids = List[Int32]()
        var vals = List[Float32]()
        merge_pairs(sm, dids, dvals, SAMP_CAP, ids, vals)
        for i in range(len(ids)):
            shp.ids_h.value()[i] = ids[i]
            shp.vals_h.value()[i] = vals[i]
        shp.npair_h.value()[0] = Int32(len(ids))
        ctx.enqueue_copy(dst_buf=shp.npair_d.value(), src_buf=shp.npair_h.value())
        if len(ids) > 0:
            ctx.enqueue_copy(dst_buf=shp.ids_d.value().create_sub_buffer[DType.int32](0, len(ids)), src_buf=shp.ids_h.value().create_sub_buffer[DType.int32](0, len(ids)))
            ctx.enqueue_copy(dst_buf=shp.vals_d.value().create_sub_buffer[DType.float32](0, len(ids)), src_buf=shp.vals_h.value().create_sub_buffer[DType.float32](0, len(ids)))
        shp.primed = True
    if has_pairs:
        ctx.enqueue_function[k_logit_add](
            X, TileTensor(shp.ids_d.value(), shape_ids_l), TileTensor(shp.vals_d.value(), shape_ids_l), TileTensor(shp.npair_d.value(), shape_n_l),
            Int32(VOCAB), BAN, grid_dim=1, block_dim=ADD_THREADS,
        )
    if (armed & (SH_SIGMA | SH_TYPICAL | SH_XTC | SH_DYN)) != 0:
        ctx.enqueue_function[k_logit_shape](
            X, TileTensor(shp.s_d.value(), shape_s_l), Int32(VOCAB),
            Float32(sm.top_n_sigma), Float32(sm.typical_p), Float32(sm.xtc_probability), Float32(sm.xtc_threshold),
            Float32(sm.dynatemp_range), Float32(sm.dynatemp_exponent), Float32(sm.temperature), sm.seed, UInt64(tpos),
            grid_dim=1, block_dim=SAMP_THREADS,
        )
    shp.ran |= armed


def qk_norm(ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], e: Int, q: Int, k: Int, rows: Int) raises:
    """qwen3: RMS-norm each q and k head (rows tokens) in place after the QKV split, before rope. No-op elsewhere."""
    comptime if QK_NORM and not QKN_MUTANT:
        var w = Int(wbuf.unsafe_ptr())
        ctx.enqueue_function[pf_head_rms[HD]](P(unsafe_from_address=q), P(unsafe_from_address=w + off[e + OFF_QN]), NORM_EPS,
            Int32(rows * NQH), grid_dim=ceildiv(rows * NQH, 64), block_dim=64)
        ctx.enqueue_function[pf_head_rms[HD]](P(unsafe_from_address=k), P(unsafe_from_address=w + off[e + OFF_KN]), NORM_EPS,
            Int32(rows * NKVH), grid_dim=ceildiv(rows * NKVH, 64), block_dim=64)


def pf_t32[L: TensorLayout](ctx: DeviceContext, a: Int, l: L) -> TileTensor[f32, L, MutAnyOrigin]:
    var b = DeviceBuffer[f32](ctx, P(unsafe_from_address=a), l.size(), owning=False)
    return rebind[TileTensor[f32, L, MutAnyOrigin]](TileTensor(b, l))


def pf_tadt[L: TensorLayout](ctx: DeviceContext, a: Int, l: L) -> TileTensor[ADT, L, MutAnyOrigin]:
    var b = DeviceBuffer[ADT](ctx, Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=a), l.size(), owning=False)
    return rebind[TileTensor[ADT, L, MutAnyOrigin]](TileTensor(b, l))


def prefill_rows(
    ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], Emb: TileTensor[f32, type_of(emb_l), MutAnyOrigin],
    Toks: TileTensor[DType.int32, type_of(toks_l), MutAnyOrigin], Kc: TileTensor[KVT, type_of(cache_l), MutAnyOrigin],
    Vc: TileTensor[KVT, type_of(cache_l), MutAnyOrigin], tab: Int, n: Int, arena: DeviceBuffer[DType.uint8],
    steer: Bool, SV: TileTensor[f32, type_of(sv_l), MutAnyOrigin],
    hid_layer: Int, hid_from: Int, hid_h: HostBuffer[f32], mut hid_rows: List[Float32], ffy: P,
) raises:
    """Rows 0..n-1 of the prompt through every layer, PT rows at a time; leaves their K/V in the cache (decode then starts at n).
    hid_layer >= 0 (xfuse .bhid tap): the residual rows after that layer for positions >= hid_from are appended to hid_rows."""
    comptime A = 4 if ADT == f32 else 2
    var b = Int(arena.unsafe_ptr())
    var xp = b
    var xbp = xp + PT * H * 4
    var tmp = xbp + PT * PF_K * A
    var qp = tmp + PT * PF_N * 4
    var kp = qp + PT * QDIM * 4
    var vp = kp + PT * KVDIM * 4
    var gp = vp + PT * KVDIM * 4
    var gf = gp + PT * NQH * 4
    var x16 = gf + PT * FFN * 4
    var wsc = x16 + PT * PF_K * 2
    var Xp = pf_t32(ctx, xp, px_l)
    var Xbp = TileTensor(DeviceBuffer[ADT](ctx, Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), PT * H, owning=False), px_l)
    var Qp = pf_t32(ctx, qp, pq_l)
    var Kp = pf_t32(ctx, kp, pkv_l)
    var Vp = pf_t32(ctx, vp, pkv_l)
    var Gp = pf_t32(ctx, gp, pg_l)
    var tp = MutPointer[Scalar[DType.int32], MutAnyOrigin](unsafe_from_address=tab)
    var ffp = ffy
    var Aop = TileTensor(DeviceBuffer[ADT](ctx, Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), PT * QDIM, owning=False), pq_l)
    var c0 = 0
    while c0 < n:
        var T = min(PT, n - c0)
        ctx.enqueue_function[k_emb_p](Emb, Xp, Toks, Int32(c0), Int32(H), grid_dim=(ceildiv(H, 256), T), block_dim=256)
        for i in range(N_LAYERS):
            var e = 1 + LSTRIDE * i
            var swa = (i % SWA_PERIOD) != SWA_FULL_PHASE
            if steer and i > 0:
                ctx.enqueue_function[k_rms_p_steer](Xp, wf(ctx, wbuf, off[e], H, h_l), Xbp, Int32(H), NORM_EPS, SV, Int32((i - 1) * H), grid_dim=T, block_dim=256)
            else:
                ctx.enqueue_function[k_rms_p](Xp, wf(ctx, wbuf, off[e], H, h_l), Xbp, Int32(H), NORM_EPS, grid_dim=T, block_dim=256)
            pf_linear[QKV, H](ctx, wbuf, off, kq, e + 1, xbp, T, tmp, x16, wsc)
            var bias = P(unsafe_from_address=Int(wbuf.unsafe_ptr()) + off[e + OFF_QKV_BIAS]) if QKV_BIAS else P(unsafe_from_address=tmp)
            ctx.enqueue_function[pf_qkv_split[QKV_BIAS]](P(unsafe_from_address=tmp), bias, P(unsafe_from_address=qp), P(unsafe_from_address=kp),
                P(unsafe_from_address=vp), Int32(QDIM), Int32(KVDIM), Int32(T), grid_dim=ceildiv(T * QKV, 256), block_dim=256)
            qk_norm(ctx, wbuf, off, e, qp, kp, T)
            if swa:
                ctx.enqueue_function[k_rope_swa_p](Qp, Int32(c0), Int32(NQH), BASE_SWA, ffp, grid_dim=(NQH, T), block_dim=NROT_SWA // 2)
                ctx.enqueue_function[k_kv_swa_p](Kc, Vc, Kp, Vp, tp, Int32(c0), BASE_SWA, Int32(i), ffp, grid_dim=(NKVH, 2, T), block_dim=HD)
            else:
                ctx.enqueue_function[k_rope_full_p](Qp, Int32(c0), Int32(NQH), BASE_FULL, ffp, grid_dim=(NQH, T), block_dim=NROT_FULL // 2)
                ctx.enqueue_function[k_kv_full_p](Kc, Vc, Kp, Vp, tp, Int32(c0), BASE_FULL, Int32(i), ffp, grid_dim=(NKVH, 2, T), block_dim=HD)
            comptime if HAS_GATE: # NQH columns: below the WMMA tile, so the decode GEMV per row
                for r in range(T):
                    gemv[0](ctx, pf_tadt(ctx, xbp + r * H * A, xb_l), wbuf, off, kq, e + OFF_GATE, NQH, H, q_gate, s_gate, pf_t32(ctx, gp + r * NQH * 4, gate_l), pf_tadt(ctx, tmp, dummy_l))
            ctx.enqueue_function[k_att_p](Qp, Kc, Vc, Gp, Aop, tp, Int32(c0 + 1), Int32(SWA_WIN if swa else 0), ATTN_SCALE, Int32(i), grid_dim=(NQH, T), block_dim=HD)
            pf_linear[H, QDIM](ctx, wbuf, off, kq, e + OFF_O, xbp, T, tmp, x16, wsc)
            ctx.enqueue_function[pf_add](P(unsafe_from_address=tmp), P(unsafe_from_address=xp), Int32(T * H), grid_dim=ceildiv(T * H, 256), block_dim=256)
            ctx.enqueue_function[k_rms_p](Xp, wf(ctx, wbuf, off[e + OFF_FFN_NORM], H, h_l), Xbp, Int32(H), NORM_EPS, grid_dim=T, block_dim=256)
            pf_linear[FFN, H](ctx, wbuf, off, kq, e + OFF_FFN_GATE, xbp, T, gf, x16, wsc)
            pf_linear[FFN, H](ctx, wbuf, off, kq, e + OFF_FFN_UP, xbp, T, tmp, x16, wsc)
            ctx.enqueue_function[pf_act_mul[ACTIVATION_GELU, ADT]](P(unsafe_from_address=gf), P(unsafe_from_address=tmp),
                Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), Int32(T * FFN), grid_dim=ceildiv(T * FFN, 256), block_dim=256)
            pf_linear[H, FFN](ctx, wbuf, off, kq, e + OFF_DOWN, xbp, T, tmp, x16, wsc)
            ctx.enqueue_function[pf_add](P(unsafe_from_address=tmp), P(unsafe_from_address=xp), Int32(T * H), grid_dim=ceildiv(T * H, 256), block_dim=256)
            if i == hid_layer and c0 + T > hid_from:
                ctx.enqueue_copy(dst_buf=hid_h.create_sub_buffer[f32](0, T * H), src_buf=DeviceBuffer[f32](ctx, P(unsafe_from_address=xp), T * H, owning=False))
                ctx.synchronize()
                for r in range(max(0, hid_from - c0), T):
                    for j in range(H):
                        hid_rows.append(hid_h[r * H + j])
        c0 += T


def slens_pass[MG: Int](
    ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], Emb: TileTensor[f32, type_of(emb_l), MutAnyOrigin],
    Toks: TileTensor[DType.int32, type_of(toks_l), MutAnyOrigin], arena: DeviceBuffer[DType.uint8], R: Int, T: Int, l_start: Int, cap_layer: Int, cap_addr: Int, ffy: P,
) raises:
    """Layers l_start.. on R = B * T rows of the arena (B micro-sequences of T tokens, no KV cache). l_start == 0 embeds Toks[0:R]
    first. cap_layer >= 0 copies the first T rows after that layer to cap_addr (the base residual a steer is added to)."""
    comptime if HAS_GATE or SWA_WIN > 0:
        raise Error("slens: needs a plain dense profile (no gate, no sliding window)")
    comptime A = 4 if ADT == f32 else 2
    var b = Int(arena.unsafe_ptr())
    var xp = b
    var xbp = xp + PTS * H * 4
    var tmp = xbp + PTS * PF_K * A
    var qp = tmp + PTS * PF_N * 4
    var kp = qp + PTS * QDIM * 4
    var vp = kp + PTS * KVDIM * 4
    var gf = vp + PTS * KVDIM * 4 + PTS * NQH * 4
    var x16 = gf + PTS * FFN * 4
    var wsc = x16 + PTS * PF_K * 2
    var Xp = pf_t32(ctx, xp, px2_l)
    var Xbp = TileTensor(DeviceBuffer[ADT](ctx, Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), PTS * H, owning=False), px2_l)
    var ffp = ffy
    var aop = Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp)
    if l_start == 0:
        ctx.enqueue_function[k_emb_s](Emb, Xp, Toks, Int32(0), Int32(H), grid_dim=(ceildiv(H, 256), R), block_dim=256)
    for i in range(l_start, N_LAYERS):
        var e = 1 + LSTRIDE * i
        ctx.enqueue_function[k_rms_s](Xp, wf(ctx, wbuf, off[e], H, h_l), Xbp, Int32(H), NORM_EPS, grid_dim=R, block_dim=256)
        pf_linear[QKV, H, MG](ctx, wbuf, off, kq, e + 1, xbp, R, tmp, x16, wsc)
        var bias = P(unsafe_from_address=Int(wbuf.unsafe_ptr()) + off[e + OFF_QKV_BIAS]) if QKV_BIAS else P(unsafe_from_address=tmp)
        ctx.enqueue_function[pf_qkv_split[QKV_BIAS]](P(unsafe_from_address=tmp), bias, P(unsafe_from_address=qp), P(unsafe_from_address=kp),
            P(unsafe_from_address=vp), Int32(QDIM), Int32(KVDIM), Int32(R), grid_dim=ceildiv(R * QKV, 256), block_dim=256)
        qk_norm(ctx, wbuf, off, e, qp, kp, R)
        ctx.enqueue_function[amar_rope_micro[HD, NROT_FULL, ROPE_NEOX, ROPE_FREQS, YARN_ON]](P(unsafe_from_address=qp), Int32(T), Int32(NQH), BASE_FULL, ffp, grid_dim=(NQH, R), block_dim=NROT_FULL // 2)
        ctx.enqueue_function[amar_rope_micro[HD, NROT_FULL, ROPE_NEOX, ROPE_FREQS, YARN_ON]](P(unsafe_from_address=kp), Int32(T), Int32(NKVH), BASE_FULL, ffp, grid_dim=(NKVH, R), block_dim=NROT_FULL // 2)
        ctx.enqueue_function[amar_attn_micro[HD, NQH, NKVH, ADT]](P(unsafe_from_address=qp), P(unsafe_from_address=kp), P(unsafe_from_address=vp), aop,
            Int32(T), ATTN_SCALE, grid_dim=(NQH, R), block_dim=HD)
        pf_linear[H, QDIM, MG](ctx, wbuf, off, kq, e + OFF_O, xbp, R, tmp, x16, wsc)
        ctx.enqueue_function[pf_add](P(unsafe_from_address=tmp), P(unsafe_from_address=xp), Int32(R * H), grid_dim=ceildiv(R * H, 256), block_dim=256)
        ctx.enqueue_function[k_rms_s](Xp, wf(ctx, wbuf, off[e + OFF_FFN_NORM], H, h_l), Xbp, Int32(H), NORM_EPS, grid_dim=R, block_dim=256)
        pf_linear[FFN, H, MG](ctx, wbuf, off, kq, e + OFF_FFN_GATE, xbp, R, gf, x16, wsc)
        pf_linear[FFN, H, MG](ctx, wbuf, off, kq, e + OFF_FFN_UP, xbp, R, tmp, x16, wsc)
        ctx.enqueue_function[pf_act_mul[ACTIVATION_GELU, ADT]](P(unsafe_from_address=gf), P(unsafe_from_address=tmp),
            Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), Int32(R * FFN), grid_dim=ceildiv(R * FFN, 256), block_dim=256)
        pf_linear[H, FFN, MG](ctx, wbuf, off, kq, e + OFF_DOWN, xbp, R, tmp, x16, wsc)
        ctx.enqueue_function[pf_add](P(unsafe_from_address=tmp), P(unsafe_from_address=xp), Int32(R * H), grid_dim=ceildiv(R * H, 256), block_dim=256)
        if i == cap_layer:
            ctx.enqueue_copy(dst_buf=DeviceBuffer[f32](ctx, P(unsafe_from_address=cap_addr), T * H, owning=False), src_buf=DeviceBuffer[f32](ctx, P(unsafe_from_address=xp), T * H, owning=False))


def slens_head(
    ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], arena: DeviceBuffer[DType.uint8], lg: DeviceBuffer[f32], lg_h: HostBuffer[f32], B: Int, T: Int,
) raises:
    """Logits of the last row of each of B micro-sequences (final norm, head GEMV per row) into lg_h [B, VOCAB]."""
    comptime A = 4 if ADT == f32 else 2
    var b = Int(arena.unsafe_ptr())
    var xp = b
    var xbp = xp + PTS * H * 4
    var tmp = xbp + PTS * PF_K * A
    for u in range(B):
        ctx.enqueue_copy(dst_buf=DeviceBuffer[f32](ctx, P(unsafe_from_address=tmp + u * H * 4), H, owning=False),
            src_buf=DeviceBuffer[f32](ctx, P(unsafe_from_address=xp + (u * T + T - 1) * H * 4), H, owning=False))
    var Xl = pf_t32(ctx, tmp, px2_l)
    var Xbp = TileTensor(DeviceBuffer[ADT](ctx, Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=xbp), PTS * H, owning=False), px2_l)
    ctx.enqueue_function[k_rms_s](Xl, wf(ctx, wbuf, off[1 + LSTRIDE * N_LAYERS], H, h_l), Xbp, Int32(H), NORM_EPS, grid_dim=B, block_dim=256)
    for u in range(B):
        gemv[0, S=HEAD_S](ctx, pf_tadt(ctx, xbp + u * H * A, xb_l), wbuf, off, kq, 2 + LSTRIDE * N_LAYERS, VOCAB, H, q_out, s_out,
            pf_t32(ctx, Int(lg.unsafe_ptr()) + u * VOCAB * 4, v1_l), pf_tadt(ctx, tmp + PTS * PF_N * 4 - 4096, dummy_l))
    ctx.enqueue_copy(dst_buf=lg_h, src_buf=lg)
    ctx.synchronize()


def slens_acc_row(p: Pointer[Float32, MutAnyOrigin], base_lsm: Pointer[Float32, MutAnyOrigin], base_p: Pointer[Float32, MutAnyOrigin], acc: Pointer[Float32, MutAnyOrigin]) -> Float64:
    """acc += log_softmax(row) - base_lsm; returns the KL(base || row) term sum p_base (lsm_base - lsm_row)."""
    var m = p[0]
    for j in range(VOCAB):
        m = max(m, p[j])
    var z: Float64 = 0
    for j in range(VOCAB):
        z += Float64(exp(p[j] - m))
    var lse = m + Float32(log(z))
    var kc: Float64 = 0
    for j in range(VOCAB):
        var dl = p[j] - lse - base_lsm[j]
        acc[j] += dl
        kc -= Float64(base_p[j]) * Float64(dl)
    return kc


def slens_emit(acc: Pointer[Float32, MutAnyOrigin], inv: Float32, kl: Float64, k: Int, id: Int, unit: Int):
    """Print the k tokens whose mean log-prob change rose most (up) and fell most (dn) for one unit."""
    var uv = List[Float32](length=k, fill=-1e30)
    var ui = List[Int](length=k, fill=-1)
    var dv = List[Float32](length=k, fill=-1e30)
    var di = List[Int](length=k, fill=-1)
    for j in range(VOCAB):
        var d = acc[j] * inv
        for sgn in range(2):
            var x = d if sgn == 0 else -d
            if x <= (uv[k - 1] if sgn == 0 else dv[k - 1]):
                continue
            var q = k - 1
            while q > 0 and (uv[q - 1] if sgn == 0 else dv[q - 1]) < x:
                if sgn == 0:
                    uv[q] = uv[q - 1]
                    ui[q] = ui[q - 1]
                else:
                    dv[q] = dv[q - 1]
                    di[q] = di[q - 1]
                q -= 1
            if sgn == 0:
                uv[q] = x
                ui[q] = j
            else:
                dv[q] = x
                di[q] = j
    var out = String("{\"id\":") + String(id) + ",\"unit\":" + String(unit) + ",\"up\":["
    for q in range(k):
        out += ("," if q > 0 else "") + "[" + String(ui[q]) + "," + String(uv[q]) + "]"
    out += "],\"dn\":["
    for q in range(k):
        out += ("," if q > 0 else "") + "[" + String(di[q]) + "," + String(-dv[q]) + "]"
    print(out + "],\"kl\":" + String(kl * Float64(inv)) + "}")


def parse_ctxs(line: String, mut out: List[List[Int]]) -> Bool:
    """\"prompts\":[[id,...],[id,...]] into out."""
    var i = json_key(line, "prompts")
    var b = line.as_bytes()
    if i < 0 or i >= len(b) or b[i] != 91:
        return False
    i += 1
    while True:
        while i < len(b) and (b[i] == 32 or b[i] == 44):
            i += 1
        if i >= len(b):
            return False
        if b[i] == 93:
            return True
        if b[i] != 91:
            return False
        i += 1
        var one = List[Int]()
        while True:
            while i < len(b) and (b[i] == 32 or b[i] == 44):
                i += 1
            if i >= len(b):
                return False
            if b[i] == 93:
                i += 1
                break
            var v = 0
            if not json_int(line, i, v) or v < 0:
                return False
            one.append(v)
        out.append(one^)


def slens_op(
    ctx: DeviceContext, wbuf: DeviceBuffer[DType.uint8], off: List[Int], kq: List[Int], Emb: TileTensor[f32, type_of(emb_l), MutAnyOrigin],
    Toks: TileTensor[DType.int32, type_of(toks_l), MutAnyOrigin], toks_h: HostBuffer[DType.int32], toks_d: DeviceBuffer[DType.int32],
    line: String, id: Int, ffy: P,
) raises:
    """{"op":"slens","id":N,"layer":L,"bank":PATH,"row0":a,"rows":m,"scale":s,"k":K,"prompts":[[ids],..]}: for bank rows a..a+m-1
    (steering vectors added after layer L at every position of each prompt) print one line per unit with the top-K up / down
    tokens of the log-prob change at the last position, averaged over the prompts, and the mean KL(base || steered)."""
    var layer = -1
    var row0 = 0
    var nrows = 0
    var kk = 8
    var scale: Float64 = 1.0
    var bank = String("")
    var ctxs = List[List[Int]]()
    var i = json_key(line, "layer")
    if i < 0 or not json_int(line, i, layer) or layer < 0 or layer >= N_LAYERS:
        raise Error("slens: layer 0.." + String(N_LAYERS - 1))
    i = json_key(line, "row0")
    if i >= 0 and not json_int(line, i, row0):
        raise Error("slens: row0")
    i = json_key(line, "rows")
    if i < 0 or not json_int(line, i, nrows) or nrows < 1:
        raise Error("slens: rows >= 1")
    i = json_key(line, "k")
    if i >= 0 and not json_int(line, i, kk):
        raise Error("slens: k")
    if kk < 1 or kk > 64:
        raise Error("slens: k 1..64")
    i = json_key(line, "scale")
    if i >= 0 and not json_float(line, i, scale):
        raise Error("slens: scale")
    i = json_key(line, "bank")
    if i < 0 or not json_str(line, i, bank):
        raise Error("slens: bank path")
    if not parse_ctxs(line, ctxs) or len(ctxs) < 1:
        raise Error("slens: prompts [[ids],..]")
    var tmax = 0
    for c in range(len(ctxs)):
        if len(ctxs[c]) < 1:
            raise Error("slens: empty prompt")
        tmax = max(tmax, len(ctxs[c]))
    if tmax > 96:
        raise Error("slens: prompts up to 96 tokens")
    var nb = min(nrows, min(PTS // tmax, 64))
    var sar = ctx.enqueue_create_buffer[DType.uint8](slens_arena_bytes())
    var lg = ctx.enqueue_create_buffer[f32](nb * VOCAB)
    var lg_h = ctx.enqueue_create_host_buffer[f32](nb * VOCAB)
    var bank_d = ctx.enqueue_create_buffer[f32](nb * H)
    var bank_h = ctx.enqueue_create_host_buffer[f32](nb * H)
    var base_lsm = List[List[Float32]]()
    var base_p = List[List[Float32]]()
    var xc = List[DeviceBuffer[f32]]()
    var ids_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX)
    # base: every prompt from the embeddings, unsteered; keep the residual after `layer` and the base log-softmax
    for c in range(len(ctxs)):
        var T = len(ctxs[c])
        for t in range(T):
            toks_h[t] = Int32(ctxs[c][t])
        ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
        xc.append(ctx.enqueue_create_buffer[f32](T * H))
        slens_pass[128](ctx, wbuf, off, kq, Emb, Toks, sar, T, T, 0, layer, Int(xc[c].unsafe_ptr()), ffy)
        slens_head(ctx, wbuf, off, kq, sar, lg, lg_h, 1, T)
        var p = lg_h.unsafe_ptr()
        var m = p[0]
        for j in range(VOCAB):
            m = max(m, p[j])
        var z: Float64 = 0
        for j in range(VOCAB):
            z += Float64(exp(p[j] - m))
        var lse = m + Float32(log(z))
        base_lsm.append(List[Float32](length=VOCAB, fill=0))
        base_p.append(List[Float32](length=VOCAB, fill=0))
        for j in range(VOCAB):
            base_lsm[c][j] = p[j] - lse
            base_p[c][j] = exp(base_lsm[c][j])
    var acc = List[Float32](length=nb * VOCAB, fill=0)
    var klv = List[Float64](length=nb, fill=0)
    var u0 = 0
    while u0 < nrows:
        var B = min(nb, nrows - u0)
        var f = open(bank, "r")
        _ = f.seek((row0 + u0) * H * 4)
        var bb = f.read_bytes(B * H * 4)
        if len(bb) != B * H * 4:
            raise Error("slens: bank " + bank + " ends before row " + String(row0 + u0 + B - 1))
        for j in range(B * H * 4):
            bank_h.unsafe_ptr().unsafe_bitcast[UInt8]()[j] = bb[j]
        ctx.enqueue_copy(dst_buf=bank_d, src_buf=bank_h)
        for j in range(nb * VOCAB):
            acc[j] = 0
        for u in range(nb):
            klv[u] = 0
        for c in range(len(ctxs)):
            var T = len(ctxs[c])
            var R = B * T
            ctx.enqueue_function[amar_micro_init](P(unsafe_from_address=Int(sar.unsafe_ptr())), P(unsafe_from_address=Int(xc[c].unsafe_ptr())),
                P(unsafe_from_address=Int(bank_d.unsafe_ptr())), Float32(scale), Int32(T), Int32(H), Int32(R * H), grid_dim=ceildiv(R * H, 256), block_dim=256)
            if R <= 128:
                slens_pass[128](ctx, wbuf, off, kq, Emb, Toks, sar, R, T, layer + 1, -1, 0, ffy)
            else:
                slens_pass[PTS](ctx, wbuf, off, kq, Emb, Toks, sar, R, T, layer + 1, -1, 0, ffy)
            slens_head(ctx, wbuf, off, kq, sar, lg, lg_h, B, T)
            var lgp = lg_h.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var accp = acc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var klp = klv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var bl = base_lsm[c].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var bp = base_p[c].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            def post(u: Int) {imm lgp, imm accp, imm klp, imm bl, imm bp}:
                klp[u] += slens_acc_row(lgp + u * VOCAB, bl, bp, accp + u * VOCAB)
            parallelize(post, B)
        var inv = Float32(1.0) / Float32(len(ctxs))
        for u in range(B):
            slens_emit(acc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]() + u * VOCAB, inv, klv[u], kk, id, u0 + u)
        u0 += B
    _ = (ids_h.unsafe_ptr(), len(xc))


def slens_arena_bytes() -> Int:
    comptime A = 4 if ADT == f32 else 2
    return PTS * H * 4 + PTS * PF_K * A + PTS * PF_N * 4 + PTS * (QDIM + 2 * KVDIM + NQH + FFN) * 4 + PTS * PF_K * 2 + PF_WS * 2


def pf_arena_bytes() -> Int:
    comptime A = 4 if ADT == f32 else 2
    return PT * H * 4 + PT * PF_K * A + PT * PF_N * 4 + PT * (QDIM + 2 * KVDIM + NQH + FFN) * 4 + PT * PF_K * 2 + PF_WS * 2


def read_prompt(path: String) raises -> List[Int]:
    var prompt = List[Int]()
    with open(path, "r") as f:
        var data = f.read_bytes()
        var val = 0
        var have = False
        for i in range(len(data)):
            var b = Int(data[i])
            if b >= 48 and b <= 57:
                val = val * 10 + (b - 48)
                have = True
            else:
                if have:
                    prompt.append(val)
                val = 0
                have = False
        if have:
            prompt.append(val)
    return prompt^


def tok_line(id: Int, tok: Int) -> String:
    return String("{\"id\":") + String(id) + ",\"tok\":" + String(tok) + "}"


def logits_topk_line(id: Int, row: HostBuffer[f32], tk: Int) -> String:
    """The top tk raw logits of the row, descending (engine.mojo's logits_topk line)."""
    var ids = List[Int](length=tk, fill=-1)
    var vals = List[Float64](length=tk, fill=-1e30)
    for vi in range(VOCAB):
        var lv = Float64(row[vi])
        var at = 0
        while at < tk and lv <= vals[at]:
            at += 1
        if at < tk:
            var j = tk - 1
            while j > at:
                ids[j] = ids[j - 1]
                vals[j] = vals[j - 1]
                j -= 1
            ids[at] = vi
            vals[at] = lv
    var tl = String("{\"id\":") + String(id) + ",\"logits_topk\":["
    for i in range(tk):
        tl += ("," if i > 0 else "") + "{\"id\":" + String(ids[i]) + ",\"logit\":" + String(vals[i]) + "}"
    return tl + "]}"


# Export-only state file for the llama.cpp bridge (P1 item 4): serve/engine.mojo's
# BAROST01 with conv_n = ssm_n = 0 and a zero salt, the first ceil(pos/KVPAGE) pages
# of the page-major pool. Spark keeps the identity page table and has no state_load.
def save_kv_state(ctx: DeviceContext, kc_d: DeviceBuffer[KVT], vc_d: DeviceBuffer[KVT], path: String, prompt: List[Int], pos: Int) raises:
    comptime if KVT != DType.float32:
        raise Error("state_save: state files store f32 KV; this engine has BARO_KVQ=" + KVQ)
    else:
        var kvn = ceildiv(pos, KVPAGE) * N_LAYERS * NKVH * KVHSTR
        var kh = ctx.enqueue_create_host_buffer[KVT](kvn)
        var vh = ctx.enqueue_create_host_buffer[KVT](kvn)
        ctx.enqueue_copy(dst_buf=kh, src_buf=DeviceBuffer[KVT](ctx, kc_d.unsafe_ptr(), kvn, owning=False))
        ctx.enqueue_copy(dst_buf=vh, src_buf=DeviceBuffer[KVT](ctx, vc_d.unsafe_ptr(), kvn, owning=False))
        ctx.synchronize()
        var head = List[UInt8]()
        var magic = String("BAROST01")
        for i in range(8):
            head.append(magic.as_bytes()[i])
        for v in [pos, 0, 0, kvn]:
            for b in range(8):
                head.append(UInt8((v >> (8 * b)) & 0xFF))
        for _ in range(32):
            head.append(0)
        for t in range(pos):
            for b in range(4):
                head.append(UInt8((prompt[t] >> (8 * b)) & 0xFF))
        with open(path, "w") as f:
            f.write_bytes(Span(head))
            f.write_bytes(Span[UInt8](unsafe_ptr=kh.unsafe_ptr().unsafe_bitcast[UInt8](), length=kvn * 4))
            f.write_bytes(Span[UInt8](unsafe_ptr=vh.unsafe_ptr().unsafe_bitcast[UInt8](), length=kvn * 4))
        print("state saved:", path, " pos", pos, " kv pages", ceildiv(pos, KVPAGE), " format BAROST01 (kv only)")


@always_inline
def le32(b: List[UInt8], o: Int) -> Int:
    return Int(b[o]) | (Int(b[o + 1]) << 8) | (Int(b[o + 2]) << 16) | (Int(b[o + 3]) << 24)


def put32(mut o: List[UInt8], v: Int):
    for b in range(4):
        o.append(UInt8((v >> (8 * b)) & 0xFF))


def parse_hid(line: String, enabled: Bool, mut layer: Int, mut file: String, mut from_pos: Int) -> String:
    """xfuse spec 4.1: hidden_layer / hidden_file / hidden_from. "" when absent or valid, else the error text; layer stays -1 on an error."""
    layer = -1
    file = String("")
    from_pos = 0
    var kl = json_key(line, "hidden_layer")
    var kf = json_key(line, "hidden_file")
    var ko = json_key(line, "hidden_from")
    if kl < 0:
        if kf >= 0 or ko >= 0:
            return "hidden_file / hidden_from need hidden_layer"
        return ""
    if not enabled:
        return "hidden_layer needs the engine started with BARO_HID=1"
    var l = 0
    if not json_int(line, kl, l):
        return "hidden_layer must be an integer"
    if l < 0 or l >= N_LAYERS:
        return "hidden_layer " + String(l) + " is out of range 0.." + String(N_LAYERS - 1)
    var f = String("")
    if kf < 0 or not json_str(line, kf, f) or f.byte_length() == 0:
        return "hidden_file (an absolute path) is required with hidden_layer"
    var fb = f.as_bytes()
    if fb[0] != 47:
        return "hidden_file must be an absolute path: " + f
    for i in range(len(fb)):
        if fb[i] == 34 or fb[i] == 92 or fb[i] < 32:
            return "hidden_file must not hold quotes, backslashes or control characters"
    var o = 0
    if ko >= 0 and (not json_int(line, ko, o) or o < 0):
        return "hidden_from must be a non-negative integer"
    layer = l
    file = f
    from_pos = o
    return ""


def parse_soft_paths(line: String, mut paths: List[String]) -> String:
    """\"embeds\":[\"/abs/a.bemb\",..] into paths (the field engine.mojo's parse_embeds reads)."""
    var i = json_key(line, "embeds")
    if i < 0:
        return ""
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 91:
        return "embeds must be an array of file paths"
    i += 1
    while True:
        while i < len(b) and (b[i] == 32 or b[i] == 44):
            i += 1
        if i >= len(b):
            return "unterminated embeds array"
        if b[i] == 93:
            break
        var path = String("")
        if not json_str(line, i, path):
            return "embeds must be an array of file paths"
        i += 1
        paths.append(path)
    return ""


def stage_soft(prompt: List[Int], pad: Int, paths: List[String], mut rows: List[Float32], mut smap: List[Int]) raises -> String:
    """xfuse spec 5 on spark: each run of `pad` ids in the prompt takes the next .bemb. rows = every file's f32 rows in order, smap[p] =
    row index of prompt position p or -1. n_tok must equal the run length, n_embd H, n_pos n_tok and row j sits at (j, j, j): spark has 1-D rope only."""
    var n = len(prompt)
    smap = List[Int](length=n, fill=-1)
    rows = List[Float32]()
    var i = 0
    var k = 0
    while i < n:
        if prompt[i] != pad:
            i += 1
            continue
        var run = 0
        while i + run < n and prompt[i + run] == pad:
            run += 1
        if k >= len(paths):
            return "prompt has more embeds_pad runs than embeds (" + String(len(paths)) + ")"
        var buf: List[UInt8]
        with open(paths[k], "r") as f:
            buf = f.read_bytes()
        if len(buf) < 20 or buf[0] != 66 or buf[1] != 69 or buf[2] != 77 or buf[3] != 66:
            return "not a BEMB file: " + paths[k]
        if le32(buf, 4) != 1:
            return "BEMB version " + String(le32(buf, 4)) + " is not 1: " + paths[k]
        var n_tok = le32(buf, 8)
        var n_embd = le32(buf, 12)
        var n_pos = le32(buf, 16)
        if n_embd != H:
            return "embeds width " + String(n_embd) + " != H " + String(H) + ": " + paths[k]
        if n_tok != run:
            return "embeds file " + String(k) + " has " + String(n_tok) + " rows but the embeds_pad run has " + String(run)
        if n_pos != n_tok:
            return "embeds n_pos " + String(n_pos) + " != n_tok " + String(n_tok) + " (spark has 1-D rope only): " + paths[k]
        var hdr = 20 + 12 * n_tok
        if len(buf) != hdr + 4 * n_tok * H:
            return "embeds file size mismatch: " + paths[k]
        for j in range(n_tok):
            if le32(buf, 20 + 12 * j) != j or le32(buf, 24 + 12 * j) != j or le32(buf, 28 + 12 * j) != j:
                return "embeds row " + String(j) + " is not at rope position (j, j, j): " + paths[k]
        var o = len(rows)
        rows.resize(o + n_tok * H, Float32(0))
        var src = (buf.unsafe_ptr() + hdr).unsafe_bitcast[Float32]()
        var dst = rows.unsafe_ptr()
        for j in range(n_tok * H):
            dst[o + j] = src[j]
        _ = len(buf)
        for j in range(n_tok):
            smap[i + j] = o // H + j
        i += run
        k += 1
    if k != len(paths):
        return "embeds has " + String(len(paths)) + " files but the prompt has " + String(k) + " embeds_pad runs"
    return ""


def write_bhid(path: String, layer: Int, pos0: Int, n_prompt: Int, flags: Int, toks: List[Int], rows: List[Float32], n: Int) raises:
    """xfuse spec 4.3: .bhid = 32-byte header, i32 token ids, f32 rows; written to path.tmp and renamed."""
    var head = List[UInt8]()
    head.append(66)
    head.append(72)
    head.append(73)
    head.append(68)
    for v in [1, n, H, layer, pos0, n_prompt, flags]:
        put32(head, v)
    for r in range(n):
        put32(head, toks[r])
    var tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write_bytes(Span(head))
        f.write_bytes(Span[UInt8](unsafe_ptr=rows.unsafe_ptr().bitcast[UInt8](), length=n * H * 4))
    var b = path
    if external_call["rename", Int32](tmp.as_c_string_slice().unsafe_ptr(), b.as_c_string_slice().unsafe_ptr()) != 0:
        raise Error("cannot rename " + tmp + " to " + path)


def main() raises:
    comptime if KVQ != "f32" and KVQ != "int8":
        raise Error("the spark profile supports f32 or int8 KV; built with unsupported BARO_KVQ=" + KVQ)

    comptime if not get_defined_int["BARO_CPU", 0]():
        comptime assert has_accelerator(), "GPU required (or build with -D BARO_CPU=1)"
    var vram_pool_pct = getenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT", "")
    if vram_pool_pct == "":
        vram_pool_pct = "10"
        _ = setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT", vram_pool_pct)
        print("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT: unset (defaulting to 10%)")
    else:
        print("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT:", vram_pool_pct)

    var ctx = DeviceContext()
    var packdir = getenv("BARO_PACK", ".work/spark/pack-q8")
    var serve = getenv("BARO_SERVE", "0") == "1"

    var gguf_path = packdir + "/pack.bin"
    try:
        var gguf = GGUFModel(gguf_path)
        print("GGUF metadata parsed dynamically: arch=" + gguf.arch + " layers=" + String(gguf.akv_int("block_count", N_LAYERS)) + " embed=" + String(gguf.akv_int("embedding_length", H)))
    except e:
        print("GGUF dynamic parse status: using comptime profile defaults (" + String(e) + ")")

    # Item 2, briefs/2026-09-16-sampling-all-models-lane.md: dumps the last

    # decode step's target row (same buffer amar_argmax_part / amar_sample_row
    # read from), one profile-agnostic capture path for the distribution test.
    # Off by default, no effect on any existing path.
    var dump_logits_path = getenv("BARO_DUMP_LOGITS", "")
    var dump_layers_path = getenv("BARO_DUMP_LAYERS", "")
    var dump_layers = dump_layers_path != ""
    # BARO_HID=1: serve requests may carry hidden_layer / hidden_file / hidden_from (xfuse spec 4: layer-L residual rows to a .bhid file)
    var hid_on = getenv("BARO_HID", "0") == "1"
    var hid_h = ctx.enqueue_create_host_buffer[f32](PT * H if hid_on else 1)
    # BARO_ABLATE file: f32 lambda[2 * N_LAYERS] (attn, ffn per layer), then v[N_LAYERS * H].
    var ablate_path = getenv("BARO_ABLATE", "")
    var ablate = ablate_path != ""
    var abl_b = List[UInt8]()
    if ablate:
        abl_b = open(ablate_path, "r").read_bytes()
        if len(abl_b) != (2 * N_LAYERS + N_LAYERS * H) * 4:
            raise Error("BARO_ABLATE: wrong file size")
    var abl_lam = abl_b.unsafe_ptr().unsafe_bitcast[Float32]()
    var abl_prev = List[Float32](length=H, fill=0.0)
    var abl_s: Float32 = 1.0  # request field "ablate_scale": every lambda times this for one request; 0 skips the edit
    # BARO_DUMP_MODIN=DIR: the module inputs of attn_output and ffn_down, f32, one file DIR/modin-<req>.f32 per request.
    # One record per position pos >= n_prompt - 1 (the position that predicts generated token pos + 1 - n_prompt; forced
    # tokens count), so a request writes n_gen records of N_LAYERS * (QDIM + FFN) f32, layer-major:
    # [attn_in L0 (QDIM), ffn_in L0 (FFN), attn_in L1, ffn_in L1, ...]. Host copies only; unset allocates nothing.
    var modin_dir = getenv("BARO_DUMP_MODIN", "")
    var modin = modin_dir != ""
    var modin_h = ctx.enqueue_create_host_buffer[ADT](N_LAYERS * (QDIM + FFN) if modin else 1)
    var modin_f = List[Float32](length=N_LAYERS * (QDIM + FFN) if modin else 1, fill=0.0)
    # BARO_STEER file: f32[N_LAYERS * H], row L is added to X after layer L (llama.cpp --control-vector
    # position). Fused into the next RMSNorm launch, so it adds no launch and no host sync.
    var steer_path = getenv("BARO_STEER", "")
    # BARO_STEER_SERVE=1: allocate the buffer so serve requests can carry "steer_file" (+ "steer_layer").
    var steer = steer_path != "" or getenv("BARO_STEER_SERVE", "0") == "1"
    var steer_now = steer_path != ""
    var gain_l = List[Int]()  # per request: neuron gains L:N:k applied to the FFN activation before the down gemv
    var gain_n = List[Int]()
    var gain_k = List[Float32]()
    var sv_d = ctx.enqueue_create_buffer[f32](N_LAYERS * H if steer else 1)
    var sv_h = ctx.enqueue_create_host_buffer[f32](N_LAYERS * H if steer else 1)
    if steer_now:
        load_steer(ctx, sv_d, sv_h, steer_path, -1)
    var SV = TileTensor(sv_d, sv_l)
    var abl_h = ctx.enqueue_create_host_buffer[f32](H)
    # BARO_IMPLANTS=FILE (mojo-neuron docs/format-implants.md): host rank-k side FFN after a layer's FFN, as engine.mojo.
    # Request fields implants (0 = off), implants_lo / _k / _scale / _layer. A loaded file turns batched prefill off.
    var imp_path = getenv("BARO_IMPLANTS", "")
    var imp_loaded = imp_path != ""
    var imp = Implants(N_LAYERS)
    if imp_loaded:
        imp.load(imp_path, H)
    var imp_on = imp_loaded
    var imp_scale: Float32 = 1.0
    var imp_lo = 0
    var imp_klim = -1
    var imp_layer = -1
    var imp_x = List[Float32](length=H, fill=0)
    var imp_dl = List[Float32](length=H, fill=0)
    var imp_xh = ctx.enqueue_create_host_buffer[ADT](H)
    var imp_h = ctx.enqueue_create_host_buffer[f32](H)
    var imp_d = ctx.enqueue_create_buffer[f32](H)
    # BARO_CAPTURE=DIR (mojo-neuron docs/format-capture.md, field x only): the FFN input row the implant hook reads, per
    # position, at BARO_CAPTURE_LAYERS. Turns batched prefill off.
    var cap_dir = getenv("BARO_CAPTURE", "")
    var cap_l = List[Bool](length=N_LAYERS, fill=False)
    if cap_dir != "":
        var ls = String("")
        for t in getenv("BARO_CAPTURE_LAYERS", "0").split(","):
            var cl = Int(t)
            if cl < 0 or cl >= N_LAYERS:
                raise Error("BARO_CAPTURE_LAYERS: layer out of range " + String(cl))
            cap_l[cl] = True
            ls += ("," if ls.byte_length() > 0 else "") + String(cl)
        with open(cap_dir + "/meta.json", "w") as f:
            f.write(String("{\"model\":\"") + getenv("BARO_CAPTURE_MODEL", packdir) + "\",\"dtype\":\"f16\",\"h\":" + String(H) + ",\"n_layers\":" + String(N_LAYERS) + ",\"fields\":\"x\",\"layers\":[" + ls + "]}\n")
    var force = List[Int]()
    var force_path = getenv("BARO_FORCE", "")
    if force_path != "":
        force = read_prompt(force_path)

    var off = List[Int]()
    var kq = List[Int]()
    var wbuf_a = load_pack(ctx, packdir, off, kq)
    var expect_entries = (3 if ROPE_FREQS else 2) + LSTRIDE * N_LAYERS
    if len(off) != expect_entries and len(off) != expect_entries + 1:
        raise Error("spark: pack index count " + String(len(off)) + " != expected " + String(expect_entries) + " (LSTRIDE=" + String(LSTRIDE) + ", N_LAYERS=" + String(N_LAYERS) + ", QK_NORM=" + String(QK_NORM) + "); rebuild pack with --rebuild")
    # BARO_TWINS=2: a second model in this process with its own copy of the pack (BARO_PACK_B, default BARO_PACK) and
    # its own KV pool; a request picks it with "engine": 1. wbuf / kc_d / vc_d are non-owning views re-bound per request.
    var twins = getenv("BARO_TWINS", "1") == "2"
    var packdir_b = getenv("BARO_PACK_B", packdir)
    var off_b = List[Int]()
    var kq_b = List[Int]()
    var wbuf_b = load_pack(ctx, packdir_b, off_b, kq_b) if twins else ctx.enqueue_create_buffer[DType.uint8](1)
    if twins:
        if len(off_b) != len(off) or len(kq_b) != len(kq):
            raise Error("BARO_PACK_B layout differs from BARO_PACK")
        for i in range(len(off)):
            if off_b[i] != off[i]:
                raise Error("BARO_PACK_B offset " + String(i) + " differs from BARO_PACK")
        for i in range(len(kq)):
            if kq_b[i] != kq[i]:
                raise Error("BARO_PACK_B quant table differs from BARO_PACK")
    var wsize = Int(getsize(packdir + "/pack.bin"))
    var wbuf = DeviceBuffer[DType.uint8](ctx, wbuf_a.unsafe_ptr(), wsize, owning=False)

    # Buffers allocated once (serve/PROTOCOL.md); a served request refills
    # toks_h/toks_d from position 0 and every kernel below only ever reads a
    # position it has itself just written this request, so no explicit KV
    # cache clear is needed between requests -- position 0 always overwrites
    # whatever an earlier request left at that slot.
    var toks_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX)
    var toks_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    var tok1_h = ctx.enqueue_create_host_buffer[DType.int32](1)

    var x_d = ctx.enqueue_create_buffer[f32](H)
    var xb_d = ctx.enqueue_create_buffer[ADT](H)
    var semantic_hidden_h = ctx.enqueue_create_host_buffer[f32](H)
    var semantic_hidden_d = ctx.enqueue_create_buffer[f32](H)
    var qkv_d = ctx.enqueue_create_buffer[f32](QKV)
    var semantic_input = SemanticInput()
    var semantic_req_loaded = False  # the live semantic_input came from a request line, not from the boot paths
    var semantic_pins = DirectionalPins()
    semantic_pins.sender_digest = getenv("BARO_SEMANTIC_SENDER_SHA256", "")
    semantic_pins.receiver_digest = getenv("BARO_SEMANTIC_RECEIVER_SHA256", "")
    semantic_pins.binding_digest = getenv("BARO_SEMANTIC_BINDING_SHA256", "")
    semantic_pins.receiver_runtime = getenv("BARO_SEMANTIC_RECEIVER_RUNTIME_SHA256", "")
    semantic_pins.receiver_tokenizer = getenv("BARO_SEMANTIC_RECEIVER_TOKENIZER_SHA256", "")
    semantic_pins.sender_runtime = getenv("BARO_SEMANTIC_SENDER_RUNTIME_SHA256", "")
    semantic_pins.sender_tokenizer = getenv("BARO_SEMANTIC_SENDER_TOKENIZER_SHA256", "")
    semantic_pins.scope_digest = getenv("BARO_SEMANTIC_SCOPE_SHA256", "")
    semantic_pins.source_layer = Int(getenv("BARO_SEMANTIC_SOURCE_LAYER", "0"))
    semantic_pins.injection_site = Int(getenv("BARO_SEMANTIC_INJECTION_SITE", "0"))
    semantic_pins.task_domain = Int(getenv("BARO_SEMANTIC_TASK_DOMAIN", "0"))
    semantic_pins.normalization_id = Int(getenv("BARO_SEMANTIC_NORMALIZATION_ID", "0"))
    semantic_pins.adapter_version = Int(getenv("BARO_SEMANTIC_ADAPTER_VERSION", "1"))
    semantic_pins.scope_revision = UInt64(Int(getenv("BARO_SEMANTIC_SCOPE_REVISION", "0")))
    semantic_pins.authority_epoch = UInt64(Int(getenv("BARO_SEMANTIC_AUTHORITY_EPOCH", "0")))
    var semantic_manifest_path = getenv("BARO_SEMANTIC_MANIFEST", "")
    var semantic_values_path = getenv("BARO_SEMANTIC_INPUT", "")
    var semantic_positions = Int(getenv("BARO_SEMANTIC_POSITIONS", "8"))
    var semantic_now_s = Int64(Int(getenv("BARO_SEMANTIC_NOW_S", "0")))
    var semantic_dump_path = getenv("BARO_SEMANTIC_DUMP", "")
    var adapter_dir = getenv("BARO_SEMANTIC_ADAPTER_DIR", "")
    var persistent_adapter = Optional[LatentMLPAdapter](None)
    if adapter_dir != "":
        persistent_adapter = Optional(LatentMLPAdapter(adapter_dir, H, 256, H))
        print("semantic adapter: persistent non-linear MLP (rank 256) loaded from", adapter_dir)

    # Per-request semantic latent (serve mode) overrides env var config
    var use_per_request = False
    if semantic_manifest_path != "" or semantic_values_path != "":
        if semantic_manifest_path == "" or semantic_values_path == "":
            raise Error("BARO_SEMANTIC_MANIFEST and BARO_SEMANTIC_INPUT must be set together")
        semantic_input = load_semantic_input(semantic_manifest_path, semantic_values_path, H, semantic_positions, semantic_now_s, semantic_pins)
        if persistent_adapter:
            persistent_adapter.value().forward_batch_in_place(semantic_input.values, semantic_input.positions)
            print("semantic adapter: applied non-linear MLP (rank 256) in-place from", adapter_dir)
        print("semantic binding:", semantic_input.binding_id(), "positions:", semantic_input.positions, "dim:", semantic_input.dim)
    var kc_a = ctx.enqueue_create_buffer[KVT](KVPOOL)
    var vc_a = ctx.enqueue_create_buffer[KVT](KVPOOL)
    var kc_b = ctx.enqueue_create_buffer[KVT](KVPOOL if twins else 1)
    var vc_b = ctx.enqueue_create_buffer[KVT](KVPOOL if twins else 1)
    var kc_d = DeviceBuffer[KVT](ctx, kc_a.unsafe_ptr(), KVPOOL, owning=False)
    var vc_d = DeviceBuffer[KVT](ctx, vc_a.unsafe_ptr(), KVPOOL, owning=False)
    var kvtab_h = ctx.enqueue_create_host_buffer[DType.int32](TPAGES)
    for i in range(TPAGES):
        kvtab_h[i] = Int32(i)
    var kvtab_d = ctx.enqueue_create_buffer[DType.int32](TPAGES)
    ctx.enqueue_copy(dst_buf=kvtab_d, src_buf=kvtab_h)
    var aob_d = ctx.enqueue_create_buffer[ADT](QDIM)
    var gate_d = ctx.enqueue_create_buffer[f32](NQH)
    var p_g_d = ctx.enqueue_create_buffer[f32](FFN)
    var fgb_d = ctx.enqueue_create_buffer[ADT](FFN)
    var dummy_d = ctx.enqueue_create_buffer[ADT](1)
    var logits_d = ctx.enqueue_create_buffer[f32](VOCAB)
    var pred_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    var trace_n = TMAX * TRACE_STRIDE if TRACE_SUM else 1
    var trace_d = ctx.enqueue_create_buffer[DType.uint32](trace_n)
    var trace_h = ctx.enqueue_create_host_buffer[DType.uint32](trace_n)
    var trace_dir = getenv("BARO_TRACE_SUM_DIR", "")
    var rope_fuse = getenv("BARO_ROPE_FUSE", "1") == "1"
    var att_split_min = 0 if getenv("BARO_ATT_SPLIT", "0") == "1" else atol(getenv("BARO_ATT_SPLIT_T", "128")) # engine.mojo's knobs
    var att_split = att_split_min < TMAX
    var att_pg = ctx.enqueue_create_buffer[DType.float32](NQH * ATT_NSMAX * (HD + 2) if att_split else 1)
    var att_pgp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(att_pg.unsafe_ptr()))
    var pf_on = not TRACE_SUM and getenv("BARO_PREFILL_ROWS", "1") != "0" and not ablate and not imp_loaded and cap_dir == ""
    var pf_arena = ctx.enqueue_create_buffer[DType.uint8](pf_arena_bytes() if pf_on else 1)
    ctx.synchronize()

    var Emb = wf(ctx, wbuf, off[0], VOCAB * H, emb_l)
    var X = TileTensor(x_d, x_l)
    var Xb = TileTensor(xb_d, xb_l)
    var Hf = TileTensor(semantic_hidden_d, hf_l)
    var Toks = TileTensor(toks_d, toks_l)
    var Pred = TileTensor(pred_d, toks_l)
    var Qkv1 = TileTensor(qkv_d, qkv1_l)
    var X1 = TileTensor(x_d, h1_l)
    var Dummy = TileTensor(dummy_d, dummy_l)
    var Q = sub_f32(ctx, qkv_d, 0, QDIM, q_l)
    var K = sub_f32(ctx, qkv_d, QDIM, KVDIM, kv_l)
    var V = sub_f32(ctx, qkv_d, QDIM + KVDIM, KVDIM, kv_l)
    var Kc = TileTensor(kc_d, cache_l)
    var Vc = TileTensor(vc_d, cache_l)
    var AoB = TileTensor(aob_d, aob_l)
    var AoB2 = TileTensor(aob_d, aob2_l)
    var G1 = TileTensor(p_g_d, ffn1_l)
    var Fgb1 = TileTensor(fgb_d, ffn1_l)
    var Gate = TileTensor(gate_d, gate_l)
    var Fgb = TileTensor(fgb_d, fgb_l)
    var Logits1 = TileTensor(logits_d, v1_l)
    var LogitsSample = TileTensor(logits_d, samp_x_l)
    var amv_d = ctx.enqueue_create_buffer[f32](AM_NB)
    var ami_d = ctx.enqueue_create_buffer[DType.int32](AM_NB)
    var Amv = TileTensor(amv_d, amv_l)
    var Ami = TileTensor(ami_d, amv_l)
    var stok_d = ctx.enqueue_create_buffer[DType.int32](1)
    var sprob_d = ctx.enqueue_create_buffer[f32](1)
    var Stok = TileTensor(stok_d, samp_o_l)
    var Sprob = TileTensor(sprob_d, samp_o_l)
    var sprob_h = ctx.enqueue_create_host_buffer[f32](1)
    var topn_ids_d = ctx.enqueue_create_buffer[DType.int32](NTOPLP)
    var topn_probs_d = ctx.enqueue_create_buffer[f32](NTOPLP)
    var topn_ids_h = ctx.enqueue_create_host_buffer[DType.int32](NTOPLP)
    var topn_probs_h = ctx.enqueue_create_host_buffer[f32](NTOPLP)
    var gmask_h = ctx.enqueue_create_host_buffer[DType.uint64]((VOCAB + 63) // 64)
    var gmask_d = ctx.enqueue_create_buffer[DType.uint64]((VOCAB + 63) // 64)
    var row_h = ctx.enqueue_create_host_buffer[f32](VOCAB)
    var dump_dir = getenv("BARO_DUMP_LOGITS_DIR", "")
    var OutNorm = wf(ctx, wbuf, off[1 + LSTRIDE * N_LAYERS], H, h_l)
    var ffp = rope_ff(wbuf, off)
    var yarn_f: Float64 = 1.0
    var yarn_orig = 0
    yarn_params(packdir, yarn_f, yarn_orig)
    comptime if not YARN_ON:
        if yarn_f != 1.0:
            raise Error("YaRN factor " + String(yarn_f) + " requested but this engine was built with -D BARO_YARN=0")
    var yarn_a_d = yarn_table(ctx, ffp, yarn_f, yarn_orig)
    var yarn_b_d = yarn_table(ctx, rope_ff(wbuf_b, off_b), yarn_f, yarn_orig) if twins else ctx.enqueue_create_buffer[f32](1)
    var ffy = P(unsafe_from_address=Int(yarn_a_d.unsafe_ptr())) if YARN_ON else ffp
    # BARO_SP_MEGA=1: greedy one-shot decode steps run in one persistent kernel (kernels/spark_mega.mojo), BARO_SP_MEGA_N
    # tokens per launch (0 = all that fit below the split-attention length). q8 packs without bias, gate or SWA only.
    var sm_on = False
    var sm_n = atol(getenv("BARO_SP_MEGA_N", "0"))
    var sm_off_h = ctx.enqueue_create_host_buffer[DType.int64](len(off))
    var sm_off_d = ctx.enqueue_create_buffer[DType.int64](len(off))
    var sm_ctr_h = ctx.enqueue_create_host_buffer[DType.uint32](4)
    var sm_ctr_d = ctx.enqueue_create_buffer[DType.uint32](4)
    var sm_force_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX)
    var sm_force_d = ctx.enqueue_create_buffer[DType.int32](TMAX)
    var sm_amv_d = ctx.enqueue_create_buffer[f32](SM_G)
    var sm_ami_d = ctx.enqueue_create_buffer[DType.int32](SM_G)
    comptime if SM_OK:
        comptime assert SM_LS == LSTRIDE and OFF_O == 2
        sm_on = getenv("BARO_SP_MEGA", "0") == "1" and yarn_f == 1.0  # the megakernel rotates with the pack's own table, no YaRN
        for i in range(len(off)):
            sm_off_h[i] = Int64(off[i])
            if kq[3 * i] != 0:
                sm_on = False
        for i in range(4):
            sm_ctr_h[i] = 0
        ctx.enqueue_copy(dst_buf=sm_off_d, src_buf=sm_off_h)
        ctx.enqueue_copy(dst_buf=sm_ctr_d, src_buf=sm_ctr_h)
        ctx.synchronize()
    print("BARO_SP_MEGA:", 1 if sm_on else 0, " grid:", SM_G, " tokens per launch:", sm_n)
    var lora_packs = List[LoraPack]()
    var lora_names = List[String]()
    var lora_env = getenv("BARO_LORA", "")
    if lora_env != "":
        for kv in lora_parse_env(lora_env):
            lora_packs.append(LoraPack(ctx, kv[0], kv[1], N_LAYERS))
            lora_packs[len(lora_packs) - 1].check_dims(H, QDIM, KVDIM, FFN)
            lora_names.append(kv[0])
            print("lora:", kv[0], " rank", lora_packs[len(lora_packs) - 1].rank, " alpha", lora_packs[len(lora_packs) - 1].alpha, " targets", len(lora_packs[len(lora_packs) - 1].kind), " bytes", lora_packs[len(lora_packs) - 1].bytes)
    var p_u_d = ctx.enqueue_create_buffer[f32](FFN if len(lora_packs) > 0 else 1)
    var ev_pol = evict_policy(getenv("BARO_KV_EVICT", "off"))
    var ev_on = ev_pol != EV_OFF
    var ev_sink = atol(getenv("BARO_KV_SINK", "4"))
    var ev_win = atol(getenv("BARO_KV_EVICT_WINDOW", "32"))
    var ev_keep = Float64(getenv("BARO_KV_EVICT_KEEP", "0.5"))
    var ev_budget = evict_budget(TMAX, ev_keep, ev_sink)
    var ev_trig = evict_trigger(TMAX)
    if ev_on:
        comptime if KVQ != "f32":
            raise Error("BARO_KV_EVICT needs the f32 KV engine (built with BARO_KVQ=" + KVQ + ")")
        if not serve or SWA_WIN > 0 or not rope_fuse or ev_sink < 0 or ev_win < 1 or ev_keep <= 0.0 or ev_keep >= 1.0:
            raise Error("BARO_KV_EVICT needs BARO_SERVE=1, a full-attention profile, BARO_ROPE_FUSE=1, BARO_KV_SINK >= 0, BARO_KV_EVICT_WINDOW >= 1 and 0 < BARO_KV_EVICT_KEEP < 1")
    var ev_w = ctx.enqueue_create_buffer[f32](NQH * TMAX if ev_on else 1)
    var ev_sums = ctx.enqueue_create_buffer[f32](NQH if ev_on else 1)
    var ev_score = ctx.enqueue_create_buffer[f32](TMAX if ev_on else 1)
    var ev_score_h = ctx.enqueue_create_host_buffer[f32](TMAX if ev_on else 1)
    var ev_keep_d = ctx.enqueue_create_buffer[DType.int32](TMAX if ev_on else 1)
    var ev_keep_h = ctx.enqueue_create_host_buffer[DType.int32](TMAX if ev_on else 1)
    var ev_scratch = ctx.enqueue_create_buffer[KVT](2 * NKVH * ev_budget * HD if ev_on else 1)
    var ready_extra = String("")
    if yarn_f != 1.0:
        ready_extra += ",\"yarn\":" + String(yarn_f)
    if len(lora_names) > 0:
        ready_extra += ",\"lora\":["
        for ln in range(len(lora_names)):
            ready_extra += ("," if ln > 0 else "") + "\"" + lora_names[ln] + "\""
        ready_extra += "]"
    if ev_on:
        ready_extra += ",\"kv_evict\":\"" + evict_name(ev_pol) + "\",\"kv_sink\":" + String(ev_sink) + ",\"kv_evict_keep\":" + String(ev_budget) + ",\"kv_evict_window\":" + String(ev_win)
    var grt: Optional[GrammarRuntime] = None
    var tg_proto: Optional[Matcher] = None
    var tg_proto_raw = String("")
    var rx = Reflex(ctx)  # serve/reflex.mojo: BARO_PROBE, per-request probe / reflex fields, BARO_RECORD_DIR

    if serve:
        print("{\"ready\":true,\"tmax\":" + String(TMAX) + ",\"mrows\":1,\"kmax\":0,\"spec_k\":0,\"pack\":\"" + packdir + "\",\"twins\":" + String(2 if twins else 1) + ",\"pack_b\":\"" + (packdir_b if twins else String("")) + "\"" + ready_extra + "}")

    # No cancel support this milestone (M4, briefs/2026-09-15-wiring-lane.md):
    # spark has no draft head and no spec decode, so a request always runs to
    # completion quickly; {"cancel":ID} lines are not sent by a client that
    # never streams past this engine's own doneness. A future round wanting
    # cancel reuses serve_proto.cancel_pending exactly as engine.mojo does.
    var req_id = 0
    var shp = ShapeState()
    while True:
        var prompt: List[Int]
        var gen_n = atol(getenv("BARO_GEN", "64"))
        var stop_seqs = List[List[Int]]()
        # Item 2, briefs/2026-09-16-sampling-all-models-lane.md: declared
        # outside the branch (engine.mojo's own one-shot path does the same)
        # so the decode loop below can read sample.temperature regardless of
        # mode; one-shot stays the default (temperature 0, greedy), matching
        # today's behaviour exactly.
        var sample = default_sample_params()
        shp.reset()
        var lora_ids = List[Int]()
        var lora_sc = List[Float32]()
        var poff = 0
        var ev_total = 0
        var ev_kept = 0
        var grammar: Optional[Matcher] = None
        var grammar_pending_think = False
        var grammar_think_buf = List[UInt8]()
        var grammar_stop = False
        var grammar_masked_draws = 0
        var grammar_accepted = 0
        var grammar_mask = Bitset(1)
        # "tool_grammar": [tools] (request field): llama-server's lazy tool-call grammar, see grammar_rt.mojo
        var tgm: Optional[Matcher] = None
        var tg_hit = False
        var tg_buf = List[UInt8]()
        var sp_state_save = String("")
        var sp_semantic_manifest_path = String("")
        var sp_semantic_values_path = String("")
        var sp_semantic_positions = 0
        var sp_semantic_now_s = Int64(0)
        var eng = 0
        var kv_from = -1
        var kv_keep = 0
        var hid_layer = -1
        var hid_file = String("")
        var hid_from = 0
        var hid_rows = List[Float32]()
        var hid_pf = 0
        var emb_pad = -1
        var emb_paths = List[String]()
        var soft_rows = List[Float32]()
        var soft_map = List[Int]()
        if serve:
            var line_in = read_line(0)
            if not line_in:
                break
            var idle_cancel = is_cancel_line(line_in.value())
            if idle_cancel[0]:
                print(idle_cancel_note(idle_cancel[1]))
                continue
            var opk = json_key(line_in.value(), "op")
            var opn = String("")
            if opk >= 0 and json_str(line_in.value(), opk, opn) and opn == "slens":
                var oid = 0
                var oi = json_key(line_in.value(), "id")
                if oi >= 0:
                    _ = json_int(line_in.value(), oi, oid)
                try:
                    slens_op(ctx, wbuf, off, kq, Emb, Toks, toks_h, toks_d, line_in.value(), oid, ffy)
                    print("{\"id\":" + String(oid) + ",\"done\":true}")
                except e:
                    print(err_line(oid, String(e)))
                continue
            prompt = List[Int]()
            var req_n = 0
            var req_spec = False
            var req_has_spec = False
            var ckpt_hints = List[Int]()
            var sp_state_load = String("")
            var sp_state_prefix = False
            var perr = parse_request(line_in.value(), req_id, prompt, req_n, req_spec, req_has_spec, stop_seqs, ckpt_hints, sample, sp_state_save, sp_state_load, sp_state_prefix, sp_semantic_manifest_path, sp_semantic_values_path, sp_semantic_positions, sp_semantic_now_s)
            if semantic_req_loaded or (semantic_manifest_path == "" and semantic_values_path == ""):
                # Per-request transfers must not poison the next plain request: a per-request input lives one
                # request (B-M14), and with boot paths set the boot input is loaded again from them.
                semantic_req_loaded = False
                semantic_input = SemanticInput()
                if semantic_manifest_path != "" or semantic_values_path != "":
                    semantic_input = load_semantic_input(semantic_manifest_path, semantic_values_path, H, semantic_positions, semantic_now_s, semantic_pins)
                    if persistent_adapter:
                        persistent_adapter.value().forward_batch_in_place(semantic_input.values, semantic_input.positions)
            if perr == "" and (sp_semantic_manifest_path != "" or sp_semantic_values_path != ""):
                if sp_semantic_manifest_path == "" or sp_semantic_values_path == "":
                    perr = "semantic_manifest and semantic_values must be set together"
                else:
                    var req_semantic_positions = sp_semantic_positions if sp_semantic_positions > 0 else semantic_positions
                    var req_semantic_now_s = sp_semantic_now_s if sp_semantic_now_s > 0 else semantic_now_s
                    semantic_input = load_semantic_input(sp_semantic_manifest_path, sp_semantic_values_path, H, req_semantic_positions, req_semantic_now_s, semantic_pins)
                    semantic_req_loaded = True
                    if persistent_adapter:
                        persistent_adapter.value().forward_batch_in_place(semantic_input.values, semantic_input.positions)
                        print("semantic adapter: applied non-linear MLP (rank 256) in-place per-request")
            steer_now = steer_path != ""
            if perr == "" and steer:
                var sf = String("")
                var sk = json_key(line_in.value(), "steer_file")
                var bank = String("")
                var bk = json_key(line_in.value(), "steer_bank")
                if bk >= 0 and json_str(line_in.value(), bk, bank):
                    var bl = -1
                    var br = -1
                    var bs: Float64 = 1.0
                    var k1 = json_key(line_in.value(), "steer_layer")
                    var k2 = json_key(line_in.value(), "steer_row")
                    var k3 = json_key(line_in.value(), "steer_scale")
                    if k1 < 0 or k2 < 0 or not json_int(line_in.value(), k1, bl) or not json_int(line_in.value(), k2, br):
                        perr = "steer_bank needs integer steer_layer and steer_row"
                    elif k3 >= 0 and not json_float(line_in.value(), k3, bs):
                        perr = "steer_scale must be a number"
                    if perr == "":
                        try:
                            load_steer_row(ctx, sv_d, sv_h, bank, bl, br, Float32(bs))
                            steer_now = True
                        except e:
                            perr = String(e)
                elif sk >= 0 and json_str(line_in.value(), sk, sf):
                    var sl = -1
                    var sk2 = json_key(line_in.value(), "steer_layer")
                    if sk2 >= 0 and not json_int(line_in.value(), sk2, sl):
                        perr = "steer_layer must be an integer"
                    if perr == "":
                        try:
                            load_steer(ctx, sv_d, sv_h, sf, sl)
                            steer_now = True
                        except e:
                            perr = String(e)
            gain_l = List[Int]()
            gain_n = List[Int]()
            gain_k = List[Float32]()
            var gk = json_key(line_in.value(), "gain")
            var gs = String("")
            if perr == "" and gk >= 0 and json_str(line_in.value(), gk, gs):
                comptime if ADT != f32:
                    perr = "gain needs f32 activations (build without BARO_ACT_BF16)"
                if not steer:
                    perr = "gain needs BARO_STEER_SERVE=1"
                try:
                    for u in gs.split(","):
                        var q = u.split(":")
                        if len(q) != 3 or Int(q[0]) < 0 or Int(q[0]) >= N_LAYERS or Int(q[1]) < 0 or Int(q[1]) >= FFN:
                            raise Error("gain wants L:N:k with L < " + String(N_LAYERS) + ", N < " + String(FFN))
                        gain_l.append(Int(q[0]))
                        gain_n.append(Int(q[1]))
                        gain_k.append(Float32(Float64(q[2])))
                except e:
                    perr = String(e)
            imp_on = imp_loaded
            imp_scale = 1.0
            imp_lo = 0
            imp_klim = -1
            imp_layer = -1
            var ln = line_in.value()
            var ikeys: List[Int] = [json_key(ln, "implants"), json_key(ln, "implants_lo"), json_key(ln, "implants_k"), json_key(ln, "implants_layer")]
            var ivals: List[Int] = [1, 0, -1, -1]
            for ii in range(4):
                if perr == "" and ikeys[ii] >= 0 and not json_int(ln, ikeys[ii], ivals[ii]):
                    perr = "implants fields must be integers (implants_scale a number)"
            var iks = json_key(ln, "implants_scale")
            var fsc: Float64 = 1.0
            if perr == "" and iks >= 0 and not json_float(ln, iks, fsc):
                perr = "implants_scale must be a number"
            if perr == "" and not imp_loaded and (ikeys[1] >= 0 or ikeys[2] >= 0 or ikeys[3] >= 0 or iks >= 0):
                perr = "implants_lo / implants_k / implants_scale / implants_layer need the engine started with BARO_IMPLANTS=FILE"
            if perr == "" and imp_loaded:
                imp_on = ivals[0] != 0
                imp_lo = ivals[1]
                imp_klim = ivals[2]
                imp_layer = ivals[3]
                imp_scale = Float32(fsc)
                if imp_klim >= 0 and imp_lo > imp_klim:
                    perr = "implants_lo " + String(imp_lo) + " is above implants_k " + String(imp_klim) + ": empty row range"
            # "engine": 0|1 picks the model; "kv_from": S + "kv_keep": N reuse KV positions 0..N of engine S's last request
            # (copied when S != engine) and prefill only prompt[N:], token by token. The caller owns that prompt[:N]
            # equals what engine S held at those positions.
            var tkeys: List[Int] = [json_key(ln, "engine"), json_key(ln, "kv_from"), json_key(ln, "kv_keep")]
            var tvals: List[Int] = [0, -1, 0]
            for ti in range(3):
                if perr == "" and tkeys[ti] >= 0 and not json_int(ln, tkeys[ti], tvals[ti]):
                    perr = "engine / kv_from / kv_keep must be integers"
            eng = tvals[0]
            kv_from = tvals[1]
            kv_keep = tvals[2]
            if perr == "" and (eng < 0 or eng > (1 if twins else 0)):
                perr = "engine " + String(eng) + " not loaded (BARO_TWINS=2 loads engine 1)"
            if perr == "" and kv_keep != 0 and (kv_from < 0 or kv_from > (1 if twins else 0) or kv_keep < 0 or kv_keep > len(prompt) - 1):
                perr = "kv_keep needs kv_from of a loaded engine and 0 < kv_keep < prompt length"
            if perr == "" and kv_keep > 0 and semantic_input.active:
                perr = "kv_keep does not combine with a semantic binding"
            if perr == "" and len(prompt) < 1:
                perr = "empty prompt"
            if perr == "" and req_n < 1:
                perr = "n must be >= 1"
            if perr == "" and ((len(prompt) + req_n > TMAX and not ev_on) or len(prompt) + 2 > TMAX):
                perr = "prompt+n exceeds TMAX " + String(TMAX)
            if perr == "":
                perr = parse_hid(ln, hid_on, hid_layer, hid_file, hid_from)
            if perr == "" and hid_layer >= 0:
                if kv_keep > 0:
                    perr = "hidden_layer does not combine with kv_keep (the rows below kv_keep are not computed)"
                elif semantic_input.active:
                    perr = "hidden_layer does not combine with a semantic binding"
                elif json_key(ln, "embeds") >= 0:
                    perr = "hidden_layer does not combine with embeds in v1"
                elif hid_from > len(prompt) + req_n - 2:
                    perr = "hidden_from " + String(hid_from) + " is past the last row " + String(len(prompt) + req_n - 2)
                else:
                    try:
                        with open(hid_file + ".tmp", "w") as hf:
                            pass
                    except e:
                        perr = "hidden_file is not writable: " + String(e)
            var emb_k = json_key(ln, "embeds")
            var emb_pk = json_key(ln, "embeds_pad")
            if perr == "" and (emb_k >= 0 or emb_pk >= 0):
                if emb_k < 0:
                    perr = "embeds_pad needs embeds"
                elif emb_pk < 0 or not json_int(ln, emb_pk, emb_pad) or emb_pad < 0 or emb_pad >= VOCAB:
                    emb_pad = -1
                    perr = "embeds needs embeds_pad, the token id of the soft run (0 <= id < " + String(VOCAB) + ")"
                elif semantic_input.active:
                    perr = "embeds does not combine with a semantic binding"
                elif kv_keep > 0:
                    perr = "embeds does not combine with kv_keep"
                else:
                    perr = parse_soft_paths(ln, emb_paths)
                    if perr == "":
                        try:
                            perr = stage_soft(prompt, emb_pad, emb_paths, soft_rows, soft_map)
                        except e:
                            perr = "embeds: " + String(e)
            if perr == "" and semantic_input.active and len(prompt) < semantic_input.positions:
                perr = "semantic binding needs at least " + String(semantic_input.positions) + " prompt positions"
            if perr == "" and semantic_input.active and semantic_input.consumed > 0:
                perr = "semantic binding was already consumed; start a new engine process for a new transfer"
            if perr == "" and sp_state_load != "":
                perr = "state_load is not wired for this engine (spark); its state files are export-only (tools/state-to-llama-slot)"
            if perr == "" and sp_state_save != "" and len(prompt) < 2:
                perr = "state_save needs a prompt of at least 2 tokens"
            # Items 3-4, briefs/2026-09-16-sampling-all-models-lane.md: spark
            # parses presence_penalty/frequency_penalty/top_logprobs (M5/C3)
            # but has never acted on them -- silently ignoring a parameter
            # the caller asked for is the inert-parameter defect P1 forbids,
            # so refuse loudly rather than serve a request that looks
            # penalized/logprob'd and isn't, until this is wired here too.
            if perr == "" and (sample.presence_penalty != 0 or sample.frequency_penalty != 0):
                perr = "presence_penalty/frequency_penalty are not yet wired for this engine (spark); only the dense/MoE engine (serve/engine.mojo) supports them"
            if perr == "" and sample.embed == 1:
                perr = "embed is not wired for this engine (spark); only the dense engine (serve/engine.mojo) emits it"
            if perr == "" and sample.hidden == 1:
                perr = "hidden is not wired for this engine (spark); use the dense engine (serve/engine.mojo)"
            if perr == "":
                perr = spark_refusals(line_in.value())
            if perr == "":
                perr = parse_lora_req(line_in.value(), lora_names, lora_ids, lora_sc)
            var schema_raw = parse_schema_field(line_in.value()) if perr == "" else String("")
            if perr == "" and schema_raw != "":
                if not grt:
                    try:
                        grt = Optional(GrammarRuntime(packdir))
                    except e:
                        perr = "response_format: grammar runtime failed to load: " + String(e)
                if perr == "" and grt.value().vocab_size != VOCAB:
                    perr = "response_format: grammar vocab_size " + String(grt.value().vocab_size) + " != engine VOCAB " + String(VOCAB)
                if perr == "":
                    try:
                        grammar = Optional(compile_schema_matcher(grt.value(), schema_raw))
                    except e:
                        perr = "response_format schema: " + String(e)
                    grammar_pending_think = parse_reasoning_field(line_in.value())
                    grammar_mask = Bitset(VOCAB)
            var tg_raw = parse_tool_grammar_field(line_in.value()) if perr == "" else String("")
            if perr == "" and tg_raw != "":
                if schema_raw != "":
                    perr = "tool_grammar does not combine with a response_format schema"
                if perr == "" and not grt:
                    try:
                        grt = Optional(GrammarRuntime(packdir))
                    except e:
                        perr = "tool_grammar: grammar runtime failed to load: " + String(e)
                if perr == "" and grt.value().vocab_size != VOCAB:
                    perr = "tool_grammar: grammar vocab_size " + String(grt.value().vocab_size) + " != engine VOCAB " + String(VOCAB)
                if perr == "" and tg_raw != tg_proto_raw:
                    try:
                        tg_proto = Optional(compile_llama_tool_matcher(grt.value(), tg_raw))
                        tg_proto_raw = tg_raw
                    except e:
                        perr = "tool_grammar: " + String(e)
                if perr == "":
                    tgm = Optional(tg_proto.value().copy())
                    grammar_mask = Bitset(VOCAB)
            abl_s = 1.0
            var abl_i = json_key(line_in.value(), "ablate_scale") if perr == "" else -1
            if abl_i >= 0:
                var abl_t: Float64 = 0
                if not ablate:
                    perr = "ablate_scale needs BARO_ABLATE"
                elif not json_float(line_in.value(), abl_i, abl_t):
                    perr = "ablate_scale must be a number"
                abl_s = Float32(abl_t)
            if perr == "":
                perr = rx.request(ctx, line_in.value())
            if perr == "" and rx.mode != 0 and (grammar.__bool__() or semantic_input.active or kv_keep > 0):
                perr = "reflex does not combine with response_format, a semantic binding or kv_keep yet"
            if perr == "" and rx.mode != 0 and (hid_layer >= 0 or len(emb_paths) > 0):
                perr = "reflex does not combine with hidden_layer or embeds (a rewind would repeat positions)"
            if perr == "" and ev_on and (rx.mode != 0 or semantic_input.active or len(gain_l) > 0 or kv_keep > 0 or imp_loaded or ablate or cap_dir != ""):
                perr = "BARO_KV_EVICT does not combine with reflex, a semantic binding, gain, kv_keep, implants, ablate or capture"
            if perr != "":
                print(err_line(req_id, perr))
                continue
            gen_n = req_n
            # Per-request teacher forcing, the same "force":[ids] field
            # serve/engine.mojo reads; absent, the request inherits BARO_FORCE.
            force = read_prompt(force_path) if force_path != "" else List[Int]()
            var fi2 = json_key(line_in.value(), "force")
            if fi2 >= 0:
                var fline = line_in.value().copy()
                var fb = fline.as_bytes()
                if fi2 < len(fb) and fb[fi2] == 91:
                    fi2 += 1
                    while True:
                        while fi2 < len(fb) and (fb[fi2] == 32 or fb[fi2] == 44):
                            fi2 += 1
                        if fi2 >= len(fb) or fb[fi2] == 93:
                            break
                        var fv = 0
                        if not json_int(fline, fi2, fv):
                            break
                        force.append(fv)
        else:
            var text_path = getenv("BARO_PROMPT_TEXT", "")
            var chat_path = getenv("BARO_CHAT", "")
            if text_path != "" or chat_path != "":
                var gguf = getenv("BARO_GGUF", "")
                if gguf == "":
                    raise Error("BARO_PROMPT_TEXT / BARO_CHAT need BARO_GGUF (tokenizer + template source)")
                var t0 = perf_counter_ns()
                var tok = Tokenizer(gguf)
                var text: String
                if chat_path != "":
                    var case_json: String
                    with open(chat_path, "r") as f:
                        case_json = f.read()
                    text = render_chat(tok.chat_template, case_json, tok.token_str(tok.bos_id), tok.token_str(tok.eos_id), tok.token_str(tok.pad_id))
                    print("chat template rendered:", text.byte_length(), "bytes (mojo-minja)")
                else:
                    with open(text_path, "r") as f:
                        text = f.read()
                prompt = tok.encode(text)
                print("tokenized", len(prompt), "ids in", Float64(perf_counter_ns() - t0) / 1e9, "s (mojo tokenizer,", tok.pre, ")")
                var ps = String()
                for i in range(len(prompt)):
                    ps += String(prompt[i]) + " "
            else:
                prompt = read_prompt(getenv("BARO_PROMPT", packdir + "/prompt-tokens.txt"))
        wbuf = DeviceBuffer[DType.uint8](ctx, wbuf_a.unsafe_ptr() if eng == 0 else wbuf_b.unsafe_ptr(), wsize, owning=False)
        kc_d = DeviceBuffer[KVT](ctx, kc_a.unsafe_ptr() if eng == 0 else kc_b.unsafe_ptr(), KVPOOL, owning=False)
        vc_d = DeviceBuffer[KVT](ctx, vc_a.unsafe_ptr() if eng == 0 else vc_b.unsafe_ptr(), KVPOOL, owning=False)
        Kc = TileTensor(kc_d, cache_l)
        Vc = TileTensor(vc_d, cache_l)
        Emb = wf(ctx, wbuf, off[0], VOCAB * H, emb_l)
        OutNorm = wf(ctx, wbuf, off[1 + LSTRIDE * N_LAYERS], H, h_l)
        ffp = rope_ff(wbuf, off)
        ffy = P(unsafe_from_address=Int((yarn_a_d if eng == 0 else yarn_b_d).unsafe_ptr())) if YARN_ON else ffp
        if kv_keep > 0 and kv_from != eng:
            var kn = ceildiv(kv_keep, KVPAGE) * (KVPOOL // TPAGES)
            ctx.enqueue_copy(dst_buf=DeviceBuffer[KVT](ctx, kc_d.unsafe_ptr(), kn, owning=False),
                src_buf=DeviceBuffer[KVT](ctx, kc_a.unsafe_ptr() if kv_from == 0 else kc_b.unsafe_ptr(), kn, owning=False))
            ctx.enqueue_copy(dst_buf=DeviceBuffer[KVT](ctx, vc_d.unsafe_ptr(), kn, owning=False),
                src_buf=DeviceBuffer[KVT](ctx, vc_a.unsafe_ptr() if kv_from == 0 else vc_b.unsafe_ptr(), kn, owning=False))
        var n_sem = semantic_input.positions if semantic_input.active else 0
        var n_prompt = len(prompt) + n_sem
        var n_total = n_prompt + gen_n
        if n_total > TMAX and not ev_on:
            raise Error("prompt + gen exceeds TMAX")
        print("prompt tokens:", n_prompt, "( sem:", n_sem, "text:", len(prompt), ") gen:", gen_n)

        for i in range(TMAX):
            if i < n_sem:
                toks_h[i] = Int32(0)
            elif i < n_prompt:
                toks_h[i] = Int32(prompt[i - n_sem])
            else:
                toks_h[i] = Int32(0)
        ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
        if ev_on:
            for i in range(TMAX):
                ev_score_h[i] = 0
            ctx.enqueue_copy(dst_buf=ev_score, src_buf=ev_score_h)
        comptime if TRACE_SUM:
            for i in range(trace_n):
                trace_h[i] = 0
            ctx.enqueue_copy(dst_buf=trace_d, src_buf=trace_h)

        var t_gen_start: Int = 0
        var generated_ids = List[Int]()
        var finish = String("length")
        ctx.synchronize()
        var t_pf_start = perf_counter_ns()
        var start = 0
        var sm_done = 0
        var sm_launches = 0
        var modin_n = 0
        if kv_keep > 0:
            start = kv_keep
        elif n_prompt > 3 and not semantic_input.active and pf_on and len(gain_l) == 0 and len(emb_paths) == 0 and len(lora_ids) == 0:  # a LoRA request prefills token by token: the batched GEMMs have no delta path
            # the last prompt row stays token-by-token: it launches the decode kernels once outside the decode timer
            # (first launches after a batched prefill cost ~5 ms, measured 2026-10-26)
            prefill_rows(ctx, wbuf, off, kq, Emb, Toks, Kc, Vc, Int(kvtab_d.unsafe_ptr()), n_prompt - 2, pf_arena, steer_now, SV, hid_layer, hid_from, hid_h, hid_rows, ffy)
            start = n_prompt - 2
            hid_pf = len(hid_rows) // H
        rx.begin()
        var pos = start - 1
        while pos + poff + 1 < n_total - 1:  # a while, not a range: the reflex rewinds by setting pos back
            pos += 1
            if pos + poff == n_prompt - 1:
                ctx.synchronize()
                t_gen_start = perf_counter_ns()
                print("prefill_s:", Float64(t_gen_start - t_pf_start) / 1e9, " prefill rows:", n_prompt - 1, " chunk: 0")
            comptime if SM_OK:
                if (sm_on and not serve and pos >= n_prompt - 1 and not semantic_input.active and not ablate and not steer_now and not imp_loaded
                        and cap_dir == "" and not modin and len(gain_l) == 0 and not dump_layers and dump_logits_path == "" and semantic_dump_path == "" and not rx.on):
                    if pos < sm_done:
                        continue
                    var nt = min(n_total - 1 - pos, att_split_min - 1 - pos)
                    if sm_n > 0:
                        nt = min(nt, sm_n)
                    if nt >= 1:
                        for j in range(nt):
                            var fj = pos + 1 + j - n_prompt
                            sm_force_h[pos + 1 + j] = Int32(force[fj]) if fj < len(force) else Int32(-1)
                        ctx.enqueue_copy(dst_buf=sm_force_d, src_buf=sm_force_h)
                        ctx.enqueue_function[amar_spark_mega[ADT]](wbuf.unsafe_ptr(), sm_off_d.unsafe_ptr(), x_d.unsafe_ptr(), xb_d.unsafe_ptr(),
                            qkv_d.unsafe_ptr(), kc_d.unsafe_ptr(), vc_d.unsafe_ptr(), kvtab_d.unsafe_ptr(), aob_d.unsafe_ptr(), fgb_d.unsafe_ptr(),
                            logits_d.unsafe_ptr(), sm_amv_d.unsafe_ptr(), sm_ami_d.unsafe_ptr(), toks_d.unsafe_ptr(), pred_d.unsafe_ptr(),
                            sm_force_d.unsafe_ptr(), sm_ctr_d.unsafe_ptr(), ffp, trace_d.unsafe_ptr(), NORM_EPS, BASE_FULL, ATTN_SCALE, Int32(H), Int32(pos), Int32(nt), grid_dim=SM_G, block_dim=SM_T)
                        sm_done = pos + nt
                        sm_launches += 1
                        continue
            if semantic_input.active and pos < n_sem:
                for i in range(H):
                    semantic_hidden_h[i] = semantic_input.values[pos * H + i]
                ctx.enqueue_copy(
                    dst_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False),
                    src_buf=semantic_hidden_h,
                )
                ctx.synchronize()
                semantic_input.mark_consumed()
            elif pos < len(soft_map) and soft_map[pos] >= 0:
                for j in range(H):
                    semantic_hidden_h[j] = soft_rows[soft_map[pos] * H + j]
                ctx.enqueue_copy(
                    dst_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False),
                    src_buf=semantic_hidden_h,
                )
                ctx.synchronize()
            else:
                ctx.enqueue_function[k_emb](Emb, X, Toks, Int32(pos), Int32(H), grid_dim=(ceildiv(H, 256), 1), block_dim=256)
            for i in range(N_LAYERS):
                var e = 1 + LSTRIDE * i


                var swa = (i % SWA_PERIOD) != SWA_FULL_PHASE
                if ablate:
                    ctx.enqueue_copy(dst_buf=abl_h, src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
                    ctx.synchronize()
                    for j in range(H):
                        abl_prev[j] = abl_h.unsafe_ptr()[j]
                var AttnNorm = wf(ctx, wbuf, off[e], H, h_l)
                var FfnNorm = wf(ctx, wbuf, off[e + OFF_FFN_NORM], H, h_l)
                if steer_now and i > 0:
                    ctx.enqueue_function[k_rms_steer](X, AttnNorm, Xb, Int32(H), NORM_EPS, SV, Int32((i - 1) * H), grid_dim=1, block_dim=256)
                else:
                    ctx.enqueue_function[k_rms](X, AttnNorm, Xb, Int32(H), NORM_EPS, grid_dim=1, block_dim=256)
                gemv[0, S=QKV_S](ctx, Xb, wbuf, off, kq, e + 1, QKV, H, q_qkv, s_qkv, Qkv1, Dummy) # split-K: QKV is narrow
                if len(lora_ids) > 0:
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_Q, Int(xb_d.unsafe_ptr()), Int(qkv_d.unsafe_ptr()))
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_K, Int(xb_d.unsafe_ptr()), Int(qkv_d.unsafe_ptr()) + QDIM * 4)
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_V, Int(xb_d.unsafe_ptr()), Int(qkv_d.unsafe_ptr()) + (QDIM + KVDIM) * 4)
                comptime if QKV_BIAS:
                    var QkvBias = wf(ctx, wbuf, off[e + OFF_QKV_BIAS], QKV, qkv1_l)
                    ctx.enqueue_function[k_bias](Qkv1, QkvBias, Int32(QKV), grid_dim=ceildiv(QKV, 256), block_dim=256)
                qk_norm(ctx, wbuf, off, e, Int(qkv_d.unsafe_ptr()), Int(qkv_d.unsafe_ptr()) + QDIM * 4, 1)
                comptime if TRACE_SUM:
                    ctx.enqueue_function[amar_trace_sum](qkv_d.unsafe_ptr(), trace_d.unsafe_ptr(), Int32(QKV), Int32(pos * TRACE_STRIDE + 3 * i), grid_dim=1, block_dim=1)
                if swa:
                    if rope_fuse:
                        ctx.enqueue_function[k_rqkv_swa](Q, Kc, Vc, K, V, kvtab_d.unsafe_ptr(), Int32(pos), BASE_SWA, Int32(i), ffp, Int32(poff), grid_dim=NQH + 2 * NKVH, block_dim=HD)
                    else:
                        ctx.enqueue_function[k_rope_swa](Q, Int32(pos), Int32(NQH), BASE_SWA, ffp, grid_dim=(NQH, 1), block_dim=NROT_SWA // 2)
                        ctx.enqueue_function[k_kv_swa](Kc, Vc, K, V, kvtab_d.unsafe_ptr(), Int32(pos), BASE_SWA, Int32(i), ffp, grid_dim=(NKVH, 2), block_dim=HD)
                else:
                    if rope_fuse:
                        ctx.enqueue_function[k_rqkv_full](Q, Kc, Vc, K, V, kvtab_d.unsafe_ptr(), Int32(pos), BASE_FULL, Int32(i), ffy, Int32(poff), grid_dim=NQH + 2 * NKVH, block_dim=HD)
                    else:
                        ctx.enqueue_function[k_rope_full](Q, Int32(pos), Int32(NQH), BASE_FULL, ffy, grid_dim=(NQH, 1), block_dim=NROT_FULL // 2)
                        ctx.enqueue_function[k_kv_full](Kc, Vc, K, V, kvtab_d.unsafe_ptr(), Int32(pos), BASE_FULL, Int32(i), ffy, grid_dim=(NKVH, 2), block_dim=HD)
                comptime if HAS_GATE:
                    gemv[0](ctx, Xb, wbuf, off, kq, e + OFF_GATE, NQH, H, q_gate, s_gate, Gate, Dummy)
                var win = SWA_WIN if swa else 0
                if ev_on and pos + 1 + ev_win > ev_trig and pos + 1 <= ev_trig:
                    var kcp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(kc_d.unsafe_ptr()))
                    ctx.enqueue_function[amar_attn_score_logits[N_LAYERS, HD, NQH, NKVH]](P(unsafe_from_address=Int(qkv_d.unsafe_ptr())), kcp, kvtab_d.unsafe_ptr(),
                        P(unsafe_from_address=Int(ev_w.unsafe_ptr())), P(unsafe_from_address=Int(ev_sums.unsafe_ptr())), Int32(pos + 1), Int32(TMAX), ATTN_SCALE, Int32(i), grid_dim=NQH, block_dim=SCORE_BLOCK)
                    ctx.enqueue_function[amar_attn_score[NQH]](P(unsafe_from_address=Int(ev_w.unsafe_ptr())), P(unsafe_from_address=Int(ev_sums.unsafe_ptr())),
                        P(unsafe_from_address=Int(ev_score.unsafe_ptr())), Int32(pos + 1), Int32(TMAX), grid_dim=ceildiv(pos + 1, SCORE_BLOCK), block_dim=SCORE_BLOCK)
                if att_split and pos + 1 >= att_split_min:
                    var span = att_span_len(pos + 1, win)
                    var ns = ceildiv(min(pos + 1, win) if win > 0 else pos + 1, span)
                    ctx.enqueue_function[k_att_sp](Q, Kc, Vc, att_pgp, kvtab_d.unsafe_ptr(), Int32(pos + 1), Int32(win), Int32(span), ATTN_SCALE, Int32(i), grid_dim=(NQH, ns), block_dim=HD)
                    ctx.enqueue_function[k_att_mg](att_pgp, Gate, AoB2, Int32(ns), grid_dim=NQH, block_dim=HD)
                else:
                    ctx.enqueue_function[k_att](Q, Kc, Vc, Gate, AoB2, kvtab_d.unsafe_ptr(), Int32(pos + 1), Int32(win), ATTN_SCALE, Int32(i), grid_dim=(NQH, 1), block_dim=HD)
                if modin and pos >= n_prompt - 1:
                    ctx.enqueue_copy(modin_h.unsafe_ptr() + i * (QDIM + FFN), aob_d)
                gemv[1, S=O_S](ctx, AoB, wbuf, off, kq, e + OFF_O, H, QDIM, q_o, s_o, X1, Dummy)
                if len(lora_ids) > 0:
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_O, Int(aob_d.unsafe_ptr()), Int(x_d.unsafe_ptr()))
                if ablate:
                    ablate_project(ctx, x_d, abl_h, abl_prev, abl_s * abl_lam[2 * i], abl_lam + 2 * N_LAYERS + i * H)
                comptime if TRACE_SUM:
                    ctx.enqueue_function[amar_trace_sum](x_d.unsafe_ptr(), trace_d.unsafe_ptr(), Int32(H), Int32(pos * TRACE_STRIDE + 3 * i + 1), grid_dim=1, block_dim=1)
                ctx.enqueue_function[k_rms](X, FfnNorm, Xb, Int32(H), NORM_EPS, grid_dim=1, block_dim=256)
                var ihl = (i + 1) % N_LAYERS if IMP_MUTANT else i  # mutant build: the set of layer i + 1 runs at layer i
                var imp_here = imp_on and imp.set_of[ihl] >= 0 and (imp_layer < 0 or imp_layer == ihl)
                if imp_here or cap_l[i]:
                    ctx.enqueue_copy(dst_buf=imp_xh, src_buf=xb_d)
                    ctx.synchronize()
                    for j in range(H):
                        imp_x[j] = imp_xh[j].cast[f32]()
                if cap_l[i]:
                    var o = List[Scalar[DType.float16]](length=H, fill=0)
                    for j in range(H):
                        o[j] = Scalar[DType.float16](max(min(imp_x[j], 65504.0), -65504.0))
                    with open(cap_dir + "/L" + String(i) + ".f16", "a") as f:
                        f.write_bytes(Span[UInt8](unsafe_ptr=o.unsafe_ptr().bitcast[UInt8](), length=H * 2))
                if len(lora_ids) > 0 and lora_has_gu(lora_packs, lora_ids, lora_sc, i):
                    var U1 = TileTensor(p_u_d, ffn1_l)
                    gemv[0](ctx, Xb, wbuf, off, kq, e + OFF_FFN_GATE, FFN, H, q_ffn, s_ffn, G1, Dummy)
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_GATE, Int(xb_d.unsafe_ptr()), Int(p_g_d.unsafe_ptr()))
                    gemv[0](ctx, Xb, wbuf, off, kq, e + OFF_FFN_UP, FFN, H, q_ffn, s_ffn, U1, Dummy)
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_UP, Int(xb_d.unsafe_ptr()), Int(p_u_d.unsafe_ptr()))
                    ctx.enqueue_function[pf_act_mul[ACTIVATION_GELU, ADT]](P(unsafe_from_address=Int(p_g_d.unsafe_ptr())), P(unsafe_from_address=Int(p_u_d.unsafe_ptr())),
                        Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=Int(fgb_d.unsafe_ptr())), Int32(FFN), grid_dim=ceildiv(FFN, 256), block_dim=256)
                elif not gateup(ctx, Xb, wbuf, off, kq, e + OFF_FFN_GATE, e + OFF_FFN_UP, FFN, H, Fgb1):
                    gemv[0](ctx, Xb, wbuf, off, kq, e + OFF_FFN_GATE, FFN, H, q_ffn, s_ffn, G1, Dummy)
                    gemv[2 if ACTIVATION_GELU else 3](ctx, Xb, wbuf, off, kq, e + OFF_FFN_UP, FFN, H, q_ffn, s_ffn, G1, Fgb1)
                comptime if ADT == f32:
                    for gi in range(len(gain_l)):
                        if gain_l[gi] == i:
                            ctx.enqueue_function[amar_scale_one](fgb_d.unsafe_ptr(), Int32(gain_n[gi]), gain_k[gi], grid_dim=1, block_dim=1)
                comptime if TRACE_SUM and ADT == f32:
                    if getenv("BARO_TRACE_FGB", "") == "1":  # debug: slot 3 i holds the FFN activation instead of qkv
                        ctx.enqueue_function[amar_trace_sum](fgb_d.unsafe_ptr(), trace_d.unsafe_ptr(), Int32(FFN), Int32(pos * TRACE_STRIDE + 3 * i), grid_dim=1, block_dim=1)
                if modin and pos >= n_prompt - 1:
                    ctx.enqueue_copy(modin_h.unsafe_ptr() + i * (QDIM + FFN) + QDIM, fgb_d)
                gemv[1, S=DOWN_S](ctx, Fgb, wbuf, off, kq, e + OFF_DOWN, H, FFN, q_down, s_down, X1, Dummy)
                if len(lora_ids) > 0:
                    lora_sites[ADT](ctx, lora_packs, lora_ids, lora_sc, i, LK_DOWN, Int(fgb_d.unsafe_ptr()), Int(x_d.unsafe_ptr()))
                if ablate:
                    ablate_project(ctx, x_d, abl_h, abl_prev, abl_s * abl_lam[2 * i + 1], abl_lam + 2 * N_LAYERS + i * H)
                if imp_here and imp.delta(imp.set_of[ihl], imp_x, imp_lo, imp_klim, imp_scale, imp_dl):
                    for j in range(H):
                        imp_h[j] = imp_dl[j]
                    ctx.enqueue_copy(dst_buf=imp_d, src_buf=imp_h)
                    ctx.enqueue_function[amar_rows_add_vec](P(unsafe_from_address=Int(x_d.unsafe_ptr())), P(unsafe_from_address=Int(imp_d.unsafe_ptr())), Int32(H), Int32(H), grid_dim=ceildiv(H, 256), block_dim=256)
                    ctx.synchronize()
                comptime if TRACE_SUM:
                    ctx.enqueue_function[amar_trace_sum](x_d.unsafe_ptr(), trace_d.unsafe_ptr(), Int32(H), Int32(pos * TRACE_STRIDE + 3 * i + 2), grid_dim=1, block_dim=1)
                if rx.on and i == rx.layer:
                    rx.at_layer(ctx, x_d, pos, n_prompt)
                if dump_layers and pos == n_prompt - 1:
                    ctx.enqueue_copy(dst_buf=semantic_hidden_h, src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
                    ctx.synchronize()
                    with open(dump_layers_path, "a") as f:
                        f.write_bytes(Span[UInt8](unsafe_ptr=semantic_hidden_h.unsafe_ptr().unsafe_bitcast[UInt8](), length=H * 4))
                if i == hid_layer and pos >= hid_from:
                    ctx.enqueue_copy(dst_buf=hid_h.create_sub_buffer[f32](0, H), src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
                    ctx.synchronize()
                    for j in range(H):
                        hid_rows.append(hid_h[j])
            if modin and pos >= n_prompt - 1:
                ctx.synchronize()
                for j in range(N_LAYERS * (QDIM + FFN)):
                    modin_f[j] = modin_h[j].cast[f32]()
                with open(modin_dir + "/modin-" + String(req_id) + ".f32", "w" if modin_n == 0 else "a") as f:
                    f.write_bytes(Span[UInt8](unsafe_ptr=modin_f.unsafe_ptr().bitcast[UInt8](), length=len(modin_f) * 4))
                modin_n += 1
            if cap_dir != "":
                var ti: List[Int32] = [Int32(prompt[pos]) if pos < len(prompt) else (Int32(generated_ids[pos - n_prompt]) if pos - n_prompt < len(generated_ids) else Int32(-1)), Int32(req_id)]
                with open(cap_dir + "/tokens.i32", "a") as f:
                    f.write_bytes(Span[UInt8](unsafe_ptr=ti.unsafe_ptr().bitcast[UInt8](), length=4))
                with open(cap_dir + "/req.i32", "a") as f:
                    f.write_bytes(Span[UInt8](unsafe_ptr=ti.unsafe_ptr().unsafe_offset(1).bitcast[UInt8](), length=4))
            if pos + poff >= n_prompt - 1:
                if steer_now:
                    ctx.enqueue_function[k_rms_steer](X, OutNorm, Xb, Int32(H), NORM_EPS, SV, Int32((N_LAYERS - 1) * H), grid_dim=1, block_dim=256)
                else:
                    ctx.enqueue_function[k_rms](X, OutNorm, Xb, Int32(H), NORM_EPS, grid_dim=1, block_dim=256)
                if semantic_dump_path != "":
                    var append_mode = getenv("BARO_SEMANTIC_DUMP_APPEND", "0") == "1"
                    if (append_mode and pos < n_prompt) or (not append_mode and pos == n_total - 2):
                        ctx.enqueue_function[k_rms_f32](X, OutNorm, Hf, Int32(H), NORM_EPS, grid_dim=1, block_dim=256)
                        ctx.enqueue_copy(
                            dst_buf=semantic_hidden_h,
                            src_buf=DeviceBuffer[f32](ctx, semantic_hidden_d.unsafe_ptr(), H, owning=False),
                        )
                        ctx.synchronize()
                        var open_flag = "a" if (append_mode and pos > 0) else "w"
                        with open(semantic_dump_path, open_flag) as f:
                            f.write_bytes(Span[UInt8](unsafe_ptr=semantic_hidden_h.unsafe_ptr().unsafe_bitcast[UInt8](), length=H * 4))
                        print("semantic extract: pos=" + String(pos) + " dim=" + String(H) + " path=" + semantic_dump_path)
                gemv[0, S=HEAD_S](ctx, Xb, wbuf, off, kq, 2 + LSTRIDE * N_LAYERS, VOCAB, H, q_out, s_out, Logits1, Dummy)
                comptime if TRACE_SUM:
                    ctx.enqueue_function[amar_trace_sum](logits_d.unsafe_ptr(), trace_d.unsafe_ptr(), Int32(VOCAB), Int32(pos * TRACE_STRIDE + 3 * N_LAYERS), grid_dim=1, block_dim=1)
                if rx.on:
                    rx.at_head(ctx, logits_d, pos, n_prompt)
                if dump_logits_path != "" and pos == n_total - 2:
                    var lg_h = ctx.enqueue_create_host_buffer[f32](VOCAB)
                    ctx.enqueue_copy(
                        dst_buf=lg_h,
                        src_buf=DeviceBuffer[f32](ctx, logits_d.unsafe_ptr(), VOCAB, owning=False),
                    )
                    ctx.synchronize()
                    with open(dump_logits_path, "w") as f:
                        var p = lg_h.unsafe_ptr().unsafe_bitcast[UInt8]()
                        f.write_bytes(Span[UInt8](unsafe_ptr=p, length=VOCAB * 4))
                    print("dumped final logits row to", dump_logits_path)
                # Item 2, briefs/2026-09-16-sampling-all-models-lane.md: at
                # temperature > 0 amar_sample_row replaces the argmax pair;
                # at 0 (including one-shot, which never sets sample) the
                # path below is untouched, byte for byte.
                var want_lp = serve and sample.top_logprobs > 0
                if want_lp and dump_dir != "":
                    ctx.enqueue_copy(dst_buf=row_h, src_buf=DeviceBuffer[f32](ctx, logits_d.unsafe_ptr(), VOCAB, owning=False))
                    ctx.synchronize()
                    with open(dump_dir + "/row-" + String(pos + 1 - n_prompt) + ".bin", "w") as f:
                        f.write_bytes(Span[UInt8](unsafe_ptr=row_h.unsafe_ptr().unsafe_bitcast[UInt8](), length=VOCAB * 4))
                if want_lp:
                    ctx.enqueue_function[k_topn](
                        LogitsSample, TileTensor(topn_ids_d, topn_l), TileTensor(topn_probs_d, topn_l),
                        Int32(VOCAB), Int32(min(sample.top_logprobs, NTOPLP)),
                        Float32(sample.temperature), Int32(sample.top_k), Float32(sample.top_p), Float32(sample.min_p),
                        grid_dim=1, block_dim=SAMP_THREADS,
                    )
                    ctx.enqueue_copy(dst_buf=topn_ids_h, src_buf=topn_ids_d)
                    ctx.enqueue_copy(dst_buf=topn_probs_h, src_buf=topn_probs_d)
                if pos + poff + 1 >= n_prompt and shape_active(sample):
                    shape_step(ctx, shp, sample, toks_d, logits_d, pos, pos + poff, packdir)
                var tg_here = tg_hit and pos + poff + 1 >= n_prompt
                var grammar_here = (grammar.__bool__() and pos + poff + 1 >= n_prompt and not grammar_pending_think) or tg_here
                if grammar_here:
                    if tg_here:
                        tool_fill_mask(tgm.value(), grammar_mask)
                    else:
                        ref mm = grammar.value()
                        mm.fill_mask(grammar_mask)
                    for i in range(len(grammar_mask.words)):
                        gmask_h[i] = grammar_mask.words[i]
                    ctx.enqueue_copy(dst_buf=gmask_d, src_buf=gmask_h)
                    grammar_masked_draws += 1
                    ctx.enqueue_function[k_sample_masked](
                        LogitsSample, Stok, Sprob, Int32(VOCAB), Float32(sample.temperature), Int32(sample.top_k),
                        Float32(sample.top_p), Float32(sample.min_p), sample.seed, UInt64(pos + poff),
                        gmask_d.unsafe_ptr(), Int32((VOCAB + 63) // 64), grid_dim=1, block_dim=SAMP_THREADS,
                    )
                    ctx.enqueue_function[k_tokcp](Stok, Toks, Int32(0), Int32(pos + 1), Int32(1), grid_dim=1, block_dim=32)
                elif sample.temperature > 0:
                    ctx.enqueue_function[k_sample](
                        LogitsSample, Stok, Sprob, Int32(VOCAB), Float32(sample.temperature), Int32(sample.top_k),
                        Float32(sample.top_p), Float32(sample.min_p), sample.seed, UInt64(pos + poff),
                        grid_dim=1, block_dim=SAMP_THREADS,
                    )
                    ctx.enqueue_function[k_tokcp](Stok, Toks, Int32(0), Int32(pos + 1), Int32(1), grid_dim=1, block_dim=32)
                else:
                    ctx.enqueue_function[k_argmax](Logits1, Amv, Ami, Int32(VOCAB), grid_dim=AM_NB, block_dim=256)
                    var fi = pos + poff + 1 - n_prompt
                    var forced = Int32(force[fi]) if fi < len(force) else Int32(-1)
                    ctx.enqueue_function[k_argmax_final](Amv, Ami, Toks, Pred, Int32(pos + 1), forced, grid_dim=1, block_dim=32)
                if serve:
                    ctx.enqueue_copy(dst_buf=tok1_h, src_buf=DeviceBuffer[DType.int32](ctx, toks_d.unsafe_ptr().unsafe_offset(pos + 1), 1, owning=False))
                    if rx.on:
                        rx.read_score(ctx, pos)
                    ctx.synchronize()
                    var new_tok = Int(tok1_h[0])
                    if rx.on:
                        var rq = rx.step(ctx, pos, n_prompt, prompt, generated_ids, new_tok, req_id)
                        if rq == -2:
                            if tgm.__bool__() and tg_hit:  # the discarded draw was masked but is never accepted
                                grammar_masked_draws -= 1
                            finish = "reflex_stop"
                            break
                        if rq >= 0:
                            if tgm.__bool__():  # tool grammar: a fresh matcher replays the kept tokens (same draws, same counts)
                                tgm = Optional(tg_proto.value().copy())
                                tg_hit = False
                                tg_buf = List[UInt8]()
                                grammar_masked_draws = 0
                                grammar_accepted = 0
                                for t in generated_ids:
                                    if tg_hit:
                                        grammar_masked_draws += 1
                                        if tool_accept(tgm.value(), t):
                                            grammar_accepted += 1
                                    else:
                                        tg_hit = tool_trigger_feed(tg_buf, tgm.value(), t)
                            pos = rq - 1
                            continue
                    if sample.logits_topk > 0:
                        ctx.enqueue_copy(dst_buf=row_h, src_buf=DeviceBuffer[f32](ctx, logits_d.unsafe_ptr(), VOCAB, owning=False))
                        ctx.synchronize()
                        print(logits_topk_line(req_id, row_h, min(sample.logits_topk, 20)))
                    if grammar.__bool__():
                        ref mm = grammar.value()
                        if new_tok < 0:
                            grammar_stop = True
                        elif grammar_pending_think:
                            if reasoning_boundary_observe(grammar_think_buf, mm.vocab[].token_bytes[new_tok]):
                                grammar_pending_think = False
                        else:
                            if mm.accept(new_tok):
                                grammar_accepted += 1
                            if mm.is_terminated():
                                grammar_stop = True
                    if tgm.__bool__():
                        if new_tok < 0:
                            grammar_stop = True
                        elif tg_hit:
                            if tool_accept(tgm.value(), new_tok):
                                grammar_accepted += 1
                        else:
                            tg_hit = tool_trigger_feed(tg_buf, tgm.value(), new_tok)
                    if grammar_stop and new_tok < 0:
                        if rx.on and rx.rec_dir != "":
                            rx.dump(ctx, "DEAD", pos, n_prompt, prompt, generated_ids, new_tok, req_id)
                        finish = "stop"
                        break
                    if want_lp:
                        var lp = 0.0
                        if sample.temperature > 0:
                            ctx.enqueue_copy(dst_buf=sprob_h, src_buf=sprob_d)
                            ctx.synchronize()
                            lp = log(Float64(sprob_h[0])) if sprob_h[0] > 0 else -1e30
                        var tl = String("{\"id\":") + String(req_id) + ",\"tok\":" + String(new_tok) + ",\"logprob\":" + String(lp) + ",\"top_logprobs\":["
                        for i in range(min(sample.top_logprobs, NTOPLP)):
                            var tid = Int(topn_ids_h[i])
                            if tid < 0:
                                break
                            if i > 0:
                                tl += ","
                            var pr = topn_probs_h[i]
                            tl += "{\"id\":" + String(tid) + ",\"logprob\":" + String(log(Float64(pr)) if pr > 0 else -1e30) + "}"
                        tl += "]}"
                        print(tl)
                    else:
                        print(rx.tok_line(req_id, new_tok) if rx.scores else tok_line(req_id, new_tok))
                    generated_ids.append(new_tok)
                    # Checked once per generated token (spark decodes m=1 at a
                    # time, unlike engine.mojo's per-window check): the tail
                    # of what has been generated so far against every stop
                    # sequence; a match ends generation right here.
                    for seq in stop_seqs:
                        if len(seq) > 0 and len(seq) <= len(generated_ids):
                            var matched = True
                            for k in range(len(seq)):
                                if generated_ids[len(generated_ids) - len(seq) + k] != seq[k]:
                                    matched = False
                                    break
                            if matched:
                                finish = "stop"
                    if finish == "stop":
                        break
                    if grammar_stop:
                        finish = "stop"
                        break
            if ev_on and pos + 1 >= ev_trig and pos + poff + 1 < n_total - 1:
                var ev_n = pos + 1
                var t_ev = perf_counter_ns()
                ctx.enqueue_copy(dst_buf=ev_score_h, src_buf=ev_score)
                ctx.synchronize()
                var ev_sc = List[Float32](length=ev_n, fill=0)
                for q in range(ev_n):
                    ev_sc[q] = ev_score_h[q]
                var kp = evict_select(ev_sc, ev_n, ev_budget, ev_sink, ev_pol, UInt64(req_id) * 1000003 + UInt64(ev_total) + 1)
                var nk = len(kp)
                if nk < ev_n:
                    for q in range(nk):
                        ev_keep_h[q] = Int32(kp[q])
                    ctx.enqueue_copy(dst_buf=ev_keep_d, src_buf=ev_keep_h)
                    var ev_kcp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(kc_d.unsafe_ptr()))
                    var ev_vcp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(vc_d.unsafe_ptr()))
                    var ev_scp = Pointer[Scalar[KVT], MutAnyOrigin](unsafe_from_address=Int(ev_scratch.unsafe_ptr()))
                    var ev_kp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ev_keep_d.unsafe_ptr()))
                    for li in range(N_LAYERS):
                        ctx.enqueue_function[amar_kv_gather[N_LAYERS, HD, NKVH]](ev_kcp, ev_vcp, kvtab_d.unsafe_ptr(), ev_kp, ev_scp, Int32(nk), Int32(li), grid_dim=(NKVH, 2, nk), block_dim=HD)
                        ctx.enqueue_function[amar_kv_scatter[N_LAYERS, HD, NKVH]](ev_kcp, ev_vcp, kvtab_d.unsafe_ptr(), ev_scp, Int32(nk), Int32(li), grid_dim=(NKVH, 2, nk), block_dim=HD)
                    ctx.enqueue_copy(dst_buf=toks_h, src_buf=toks_d)
                    ctx.synchronize()
                    var ev_pend = toks_h[ev_n]
                    for q in range(nk):
                        toks_h[q] = toks_h[kp[q]]
                    toks_h[nk] = ev_pend
                    ctx.enqueue_copy(dst_buf=toks_d, src_buf=toks_h)
                    for q in range(TMAX):
                        ev_score_h[q] = 0
                    ctx.enqueue_copy(dst_buf=ev_score, src_buf=ev_score_h)
                    ctx.synchronize()
                    poff += ev_n - nk
                    ev_total += ev_n - nk
                    ev_kept = nk
                    pos = nk - 1
                    print("kv evict:", evict_name(ev_pol), " rows", ev_n, "->", nk, " dropped total", ev_total, " in", Float64(perf_counter_ns() - t_ev) / 1e6, "ms")
        ctx.synchronize()
        var dt = Float64(perf_counter_ns() - t_gen_start) / 1e9
        var n_gen = len(generated_ids) if serve else gen_n
        if serve and rx.on and rx.rec_dir != "" and finish == "length":
            rx.dump(ctx, "CAP", n_prompt + n_gen - 2, n_prompt, prompt, generated_ids, -1, req_id)
        if sm_on:
            ctx.enqueue_copy(dst_buf=sm_ctr_h, src_buf=sm_ctr_d)
            ctx.synchronize()
            print("spark mega launches:", sm_launches, " fail word:", sm_ctr_h[2], "" if sm_ctr_h[2] == 0 else " NOT-RESIDENT: a grid barrier timed out, tokens after it are invalid")
        var sp_bytes = getenv("BARO_SP_BYTES", "")
        if sp_bytes != "" and not serve:
            # byte test of a decode path: every K and V row written by this request (all layers), the last logits row and the last x
            var tv = n_prompt + n_gen - 1
            var kn = ((tv - 1) // KVPAGE + 1) * N_LAYERS * NKVH * KVHSTR
            var kh = ctx.enqueue_create_host_buffer[KVT](kn)
            var vh = ctx.enqueue_create_host_buffer[KVT](kn)
            var lh = ctx.enqueue_create_host_buffer[f32](VOCAB)
            var xh = ctx.enqueue_create_host_buffer[f32](H)
            ctx.enqueue_copy(dst_buf=kh, src_buf=DeviceBuffer[KVT](ctx, kc_d.unsafe_ptr(), kn, owning=False))
            ctx.enqueue_copy(dst_buf=vh, src_buf=DeviceBuffer[KVT](ctx, vc_d.unsafe_ptr(), kn, owning=False))
            ctx.enqueue_copy(dst_buf=lh, src_buf=DeviceBuffer[f32](ctx, logits_d.unsafe_ptr(), VOCAB, owning=False))
            ctx.enqueue_copy(dst_buf=xh, src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
            ctx.synchronize()
            comptime ES = size_of[Scalar[KVT]]()
            with open(sp_bytes, "w") as f:
                for t in range(tv):
                    for li in range(N_LAYERS):
                        for hh in range(NKVH):
                            var o = (((t // KVPAGE) * N_LAYERS + li) * NKVH + hh) * KVHSTR + (t % KVPAGE) * HD
                            f.write_bytes(Span[UInt8](unsafe_ptr=kh.unsafe_ptr().unsafe_offset(o).unsafe_bitcast[UInt8](), length=HD * ES))
                            f.write_bytes(Span[UInt8](unsafe_ptr=vh.unsafe_ptr().unsafe_offset(o).unsafe_bitcast[UInt8](), length=HD * ES))
                f.write_bytes(Span[UInt8](unsafe_ptr=lh.unsafe_ptr().unsafe_bitcast[UInt8](), length=VOCAB * 4))
                f.write_bytes(Span[UInt8](unsafe_ptr=xh.unsafe_ptr().unsafe_bitcast[UInt8](), length=H * 4))
            print("BARO_SP_BYTES:", tv, "positions,", tv * N_LAYERS * NKVH * 2 * HD * ES + VOCAB * 4 + H * 4, "bytes ->", sp_bytes)
        ctx.enqueue_copy(dst_buf=toks_h, src_buf=toks_d)
        ctx.synchronize()
        var s = String("")
        for i in range(n_prompt, n_prompt + n_gen if poff == 0 else n_prompt):
            s += String(Int(toks_h[i])) + " "
        print("generated:", s)
        comptime if TRACE_SUM:
            if trace_dir != "":
                ctx.enqueue_copy(dst_buf=trace_h, src_buf=trace_d)
                ctx.synchronize()
                with open(trace_dir + "/trace-" + String(req_id) + ".bin", "w") as f:
                    f.write_bytes(Span[UInt8](unsafe_ptr=trace_h.unsafe_ptr().unsafe_bitcast[UInt8](), length=(n_prompt + n_gen - 1) * TRACE_STRIDE * 4))
                print("trace sums:", trace_dir + "/trace-" + String(req_id) + ".bin", " positions", n_prompt + n_gen - 1, " stride", TRACE_STRIDE)
        if len(force) > 0 and poff == 0:
            ctx.enqueue_copy(dst_buf=toks_h, src_buf=pred_d)
            ctx.synchronize()
            var ps = String("")
            var agree = 0
            for i in range(n_prompt, n_prompt + n_gen):
                ps += String(Int(toks_h[i])) + " "
                if i - n_prompt < len(force) and Int(toks_h[i]) == force[i - n_prompt]:
                    agree += 1
            print("predicted:", ps)
            print("forced agreement:", agree, "/", min(n_gen, len(force)))
        if semantic_input.active:
            print("semantic consume_count=" + String(semantic_input.consumed) + " binding=" + semantic_input.binding_id())
        print("tok/s_gen:", Float64(n_gen) / dt, "(", n_gen, "steps,", dt, "s )")
        if grammar.__bool__():
            # Gate 4 (bench/grammar-protocol.md), the dense engine's receipt line: every masked draw must be accepted.
            print("grammar masked draws:", grammar_masked_draws, " accepted:", grammar_accepted, " terminated:", grammar_stop,
                  "" if grammar_masked_draws == grammar_accepted else " MISMATCH: masked draws != accepted")
        if tgm.__bool__():
            print("tool grammar triggered:", tg_hit, " masked draws:", grammar_masked_draws, " accepted:", grammar_accepted, " rejected:", tgm.value().rejected,
                  "" if grammar_masked_draws == grammar_accepted else " MISMATCH: masked draws != accepted")
        if sp_state_save != "":
            save_kv_state(ctx, kc_d, vc_d, sp_state_save, prompt, n_prompt - 1)
        if serve and hid_layer >= 0:
            var hid_want = max(0, n_prompt + n_gen - 1 - hid_from)
            if len(hid_rows) // H < hid_want:
                print(err_line(req_id, "hidden dump lost rows: " + String(len(hid_rows) // H) + " of " + String(hid_want)))
            else:
                try:
                    var hid_tok = List[Int]()
                    for r in range(hid_want):
                        var hp = hid_from + r
                        hid_tok.append(prompt[hp] if hp < n_prompt else generated_ids[hp - n_prompt])
                    write_bhid(hid_file, hid_layer, hid_from, n_prompt, 1 if hid_pf > 0 else 0, hid_tok, hid_rows, hid_want)
                    print("{\"id\":" + String(req_id) + ",\"hid\":{\"rows\":" + String(hid_want) + ",\"layer\":" + String(hid_layer) + ",\"file\":\"" + hid_file + "\"}}")
                except e:
                    print(err_line(req_id, "hidden_file: " + String(e)))
        if serve:
            var tok_s = Float64(n_gen - 1) / dt if n_gen > 1 else 0.0
            var lora_done = String("")
            for la in range(len(lora_ids)):
                lora_done += ("+" if la > 0 else "") + lora_names[lora_ids[la]]
            lora_done = String(",\"lora\":\"") + lora_done + "\"" if len(lora_ids) > 0 else String("")
            var shape_done = String(",\"shape\":\"") + shape_word(shp.ran) + "\"" if shp.ran != 0 else String("")
            var ev_done = String(",\"evicted\":") + String(ev_total) + ",\"kv_kept\":" + String(ev_kept) if ev_on else String("")
            print(
                "{\"id\":" + String(req_id) + ",\"done\":true,\"n\":" + String(n_gen)
                + ",\"prefill_s\":" + String(Float64(t_gen_start - t_pf_start) / 1e9)
                + ",\"decode_s\":" + String(dt) + ",\"tok_s\":" + String(tok_s)
                + ",\"finish\":\"" + finish + "\"" + lora_done + ev_done + shape_done + rx.done_field() + "}"
            )
        else:
            break
