"""qwen4exp (Qwen3.8-Flash-Next) forward, plan p8 v0.

GEMVs run on the GPU, picked per tensor by its ggml type (kernels/q4x_kernels.mojo),
and so do the small ops (norms, hyper-connection mix, SSM glue, attention, FFN
glue), in the order of llama.cpp src/models/qwen4exp.cpp (1744c6bde). The residual
stream lives on the device; the host keeps the router top-10, the expert slot
cache and the sparse indexer selection past IDX_W tokens. Weights come from the
mmap'd GGUF shards (serve/shard_index.mojo): dense tensors are uploaded once, the
routed experts of a layer are copied per batch, the PLE table is read 16 rows
at a time.

One forward over a batch of T tokens (layer-major, every weight read once per batch,
every multi-row GEMM calling the m=1 dot in the same per-element order); decode is
the T=1 batch, prefill the whole prompt.

usage: q4x FIRST_SHARD N_GEN TOK...      env Q4X_DUMP=1 prints block sums
       Q4X_FORCE=id,id,...  teacher-forces these ids after the prompt
       Q4X_PROF=1 synchronizes at block boundaries so the prof line is per block
       Q4X_TMAX=N KV cache length (default 8192)
       Q4X_ECACHE_GB=N expert slot cache size (default: VRAM free after the dense/KV buffers minus Q4X_ECACHE_MARGIN_MB, default 2048)
       Q4X_ZC=0 do not hipHostRegister the expert region (CUDA defaults to this; set Q4X_ZC=1 to opt in)
       Q4X_PREFAULT=0 skip synchronous MADV_POPULATE_READ for the unpaged expert map (default: enabled)
       Q4X_EXPERTS=path writes the routed expert ids, one line per layer per token: "il id0 .. id9"
       Q4X_MTP_TRACE=path writes draft routes and verify miss bytes (diagnostic)
       Q4X_KEEP=path routes only to the listed experts, lines "il id" (router logit of every other expert -inf before
           softmax and top-k, as a pruned file with the same router would; at least TOPK per layer)
       Q4X_WARM=path preloads experts at start, lines "il id" in priority order (tools/q4x-warm.mojo), up to 80% of the slots;
           default FIRST_SHARD.warm when that file exists, Q4X_WARM=0 turns it off
       Q4X_SPARSE=1 enables the sparse indexer past IDX_W tokens (default dense: the sparse selection moves with
           f32 drift at the block cut and lost the 2766-token gate, 87.5% vs dense 100%; Q4X_DENSE=1 forces dense)
       Q4X_IDXW=N sparse-indexer window (default 2051; small values exercise the sparse path on short prompts)
       Q4X_IDXDBG=1 prints the sparse selection per attention layer (SEL/IDX/IDXCHK lines, host recompute of k/q_proj)
       Q4X_PREFILL=1 runs the prompt as one batched forward (batch buffers sized Q4X_TMAX); Q4X_CHUNK=N runs a single
           sequence as forwards of N tokens instead (byte-identical, buffers sized N: for a Q4X_TMAX whose buffers do not
           fit; 1.5x slower at 8192 as 4 x 2048, each chunk refetches its experts); Q4X_SEQ=N splits the prompt into
           sequences of N tokens processed together in one forward (states per sequence, attention within a sequence)
       Q4X_ATTSPLIT=N decode attention (T = 1, dense) runs as three byte-exact kernels once the context has N tokens (default 512, 0 = the one-kernel path)
       Q4X_STDIN=1 resident mode: one request per stdin line "TAG N_GEN [@VEC] TOK...", engine state reset between requests
           (the expert cache stays warm); prints "out TAG ids id..." after each request's own report lines and appends
           "TAG hidden_rows att_rows" per request to Q4X_INDEX=path; @VEC = this request's Q4X_VEC file (ids from
           Q4X_VEC_IDS, else VEC.ids, the Q4X_SOFT_OUT format); Q4X_SOFT_OUT is then a directory: each request writes
           its soft rows to DIR/TAG (+ DIR/TAG.ids)
       BARO_SERVE=1 BARO_PACK=FIRST_SHARD serves the baro-serve line protocol (serve/PROTOCOL.md): ready line with tmax=Q4X_TMAX,
           per-token {"id","tok"} lines, a done line, stop sequences, greedy only (sampling fields answer an error line)
       Q4X_HIDDEN=path appends the final-norm hidden of every position as bf16 rows (2560 x 2 B), count in path.n;
           Q4X_HIDDEN_F32=1 writes f32 rows instead; Q4X_HIDDEN_TAIL=K writes only the last K positions of each forward
       Q4X_DUMP_ATT=path appends, per forward, the last Q4X_DUMP_TAIL (default 12) positions of the last attention layer
           (il 47): first their q rows after qk-norm and rope (NQ x HD f32), then their attn_output rows (H f32)
       Q4X_STOP=id ends generation at that id once the forced ids are consumed (the id is still printed)
       Q4X_VEC=path Q4X_VEC_IDS=id,id,... after the prompt, one step per f32 row (2560 x 4 B) whose input is that
           vector in place of the token_embd row; the id is still appended for the per-layer n-gram embedding
       Q4X_SOFT=m after the prompt, m soft steps: input softmax(top-K logits) . token_embd rows (engine dequant),
           rescaled to Q4X_SOFT_NORM (0 = unscaled), PLE id = the step's greedy token; Q4X_SOFT_K=K (default 1024: top-64 missed cos 0.999 on 1 of 20 prompts);
           Q4X_SOFT_OUT=path writes the m f32 rows and path.ids (replay with Q4X_VEC / Q4X_VEC_IDS); needs Q4X_PREFILL=1
       Q4X_MTP=path loads the MTP head (use the main GGUF for the embedded 35B head, or the separate Flash-Next MTP GGUF)
       Q4X_SPEC=K greedy speculative decoding with up to K MTP drafts per verify window (needs Q4X_MTP); a draft
           enters the window while the MTP head's probability is >= Q4X_SPEC_P (default 0.5). The recurrent states
           keep K+2 slots per layer, so a rejected draft costs no recompute; output ids equal plain decoding.
           Q4X_DRAFT_VOCAB=N: drafts are argmax over the first N output rows (default 65536; low ids are the common
           BPE merges), the verify head always covers the full vocabulary
       Q4X_CPUMISS=N computes up to N missed experts per layer on the CPU from the mmap (Q2_0 experts) while the
           GPU runs the hits; the other misses are copied to VRAM as before (default 0: every miss is copied)
       Q4X_PACK=experts.bin paged experts (lane moe-paging, docs/moe-xpack.md): the GGUF expert region is neither populated
           nor pinned; a VRAM miss is served from a pinned-RAM tier, else by an O_DIRECT io_uring read of the expert's one
           record (all SSD reads of a layer in flight together), then one host-to-device copy. Routing is unchanged.
           Q4X_RAM_GB=N size of the pinned-RAM tier (fractions allowed, default 1; at least 64 slots)
           Q4X_RAM_EXCL=1 exclusive victim tier: a VRAM eviction saves the expert to RAM with a device-to-host copy
               (default 0: inclusive, every expert stays in the RAM slot it was read into, by recency, no copy back)
           Q4X_PROFILE=path hot-expert profile (use counts): read at start to preload VRAM then RAM, hottest first,
               rewritten after every request; Q4X_PRELOAD=0 reads and writes the profile without preloading
           Q4X_PACK_CHECK=1 verifies the checksum of every record read from the SSD
           prints one "paging" line per request: VRAM/RAM hit % per routed use, SSD reads and MB/token, disk wait
       Q4X_PLE_PREFETCH=1 asks the kernel (madvise WILLNEED) for the per-layer embedding rows of a forward before layer 0
"""
from std.sys import argv, get_defined_int
from std.builtin.sort import sort
from std.os import getenv, setenv
from latent_mlp import LatentMLPAdapter
from std.os.path import exists
from std.math import sqrt, exp, log, cos, sin
from std.ffi import external_call
from gpu_rt import RT_CUDA, rt_host_alloc_flags, rt_host_register_flags, rt_lib, rt_name
from std.memory import bitcast, alloc
from max.algorithm import parallelize
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer, DeviceEvent, HostBuffer
from layout import TileTensor, TensorLayout, row_major, Idx
from shard_index import ShardIndex, TensorRef, ggml_row_bytes
from dflash import DFlash
from q4x_cpu import cpu_experts
from xpack import XPack
from xring import XRing, xr_pages
from xpager import XPager, xp_rank, xp_profile_read, xp_profile_write
from serve_proto import read_line, parse_request, default_sample_params, cancel_pending, is_cancel_line, idle_cancel_note, json_key, json_str
from sha256 import sha256
from q4x_kernels import (
    amar_q4x_loop_scale, amar_q4x_loop_norm_rms, amar_q4x_loop_proj_a, amar_q4x_loop_proj_b, amar_q4x_loop_blend_entry, amar_q4x_loop_blend_mix,
    amar_q4x_gemm, amar_q4x_q4k_row, amar_q4x_q3k_row, amar_q4x_q80_row, amar_q4x_bf16_row, amar_q4x_iq_row, amar_q4x_delta, amar_q4x_fmv, amar_q4x_fmv32,
    amar_q4x_gnorm, amar_q4x_gnorm_ffn, amar_q4x_hcdown, amar_q4x_hcdown_q80, amar_q4x_hcdown_split, amar_q4x_hcup, amar_q4x_hcup_q80, amar_q4x_shexp_gu_q80, amar_q4x_swiglu, amar_q4x_hcmix, amar_q4x_bcast,
    amar_q4x_ssm_conv,     amar_q4x_qkprep, amar_q4x_attn, amar_q4x_ffn_out,
    amar_q4x_qkprep_mrope, amar_q4x_qkprep_mrope_kvbf16, amar_q4x_qkprep_mrope_kbf16, amar_q4x_qkprep_mrope_vbf16,
    amar_q4x_ple_gate, amar_q4x_ple_conv, amar_q4x_router, amar_q4x_router_lookup, amar_q4x_build_tiles, Q4X_SEL,
    amar_q4x_argmax_p, amar_q4x_argmax_r, amar_q4x_mtp_in, amar_q4x_mtp_tab, amar_q4x_attn_g,
    amar_q4x_attn_sc, amar_q4x_attn_sm, amar_q4x_attn_out,
    amar_q4x_qkprep_kvbf16, amar_q4x_attn_kvbf16, amar_q4x_attn_g_kvbf16, amar_q4x_attn_sc_kvbf16, amar_q4x_attn_out_kvbf16,
    amar_q4x_qkprep_kbf16, amar_q4x_attn_kbf16, amar_q4x_attn_g_kbf16, amar_q4x_attn_sc_kbf16, amar_q4x_attn_out_kbf16,
    amar_q4x_qkprep_vbf16, amar_q4x_attn_vbf16, amar_q4x_attn_g_vbf16, amar_q4x_attn_sc_vbf16, amar_q4x_attn_out_vbf16,
)

from std.sys import get_defined_int

comptime IS_35B = get_defined_int["Q4X_35B", 0]() != 0
comptime IMG_CAP = get_defined_int["BARO_IMG_CAP", 4096]()


def env_on(name: String) -> Bool:
    var v = getenv(name, "")
    return v != "" and v != "0"


def sha256_hex(path: String) raises -> String:
    var data = List[UInt8]()
    with open(path, "r") as f:
        data = f.read_bytes()
    var digest = sha256(Span(data))
    var out = String("")
    for i in range(32):
        var b = Int(digest[i])
        var hi = b // 16
        var lo = b % 16
        out += chr(hi + 48) if hi < 10 else chr(hi + 87)
        out += chr(lo + 48) if lo < 10 else chr(lo + 87)
    return out^
comptime f32 = DType.float32
comptime bf16 = DType.bfloat16
comptime u8 = DType.uint8
comptime i32 = DType.int32
comptime i64 = DType.int64
comptime H = 2048 if IS_35B else 2560
comptime HC = 4
comptime HCD = HC * H
comptime NL = 40 if IS_35B else 48
comptime EPS = Float32(1e-6)
comptime NE = 256 if IS_35B else 512
comptime TOPK = 8 if IS_35B else 10
comptime FF = 512 if IS_35B else 640
comptime NQ = 16 if IS_35B else 24
comptime NKV = 2
comptime HD = 256
comptime NROT = 64
comptime ROPE_BASE = Float32(10000000.0)
comptime SK = 16
comptime SV = 32 if IS_35B else 48
comptime SD = 128
comptime OD = SV * SD
comptime CONV_CH = 8192 if IS_35B else 10240
comptime PLE_L = 1
comptime PLE_HEADS = 8 if IS_35B else 16
comptime PLE_DIM = 128 if IS_35B else 160
comptime PLE_EOS = 248044
comptime PLE_HIST = 9
comptime VOCAB = 248320
comptime IMAGE_PAD = 248056
comptime YMAX = 262144
comptime IDX_D = 128
comptime IDX_H = 4
comptime IDX_R = 4
comptime IDX_W = 2048 + IDX_R - 1
comptime IO_N = (8256 + SV * SD) if IS_35B else (10336 + SV * SD)
comptime ESTAGE = 32 << 20
comptime WARM_PCT = 80
comptime BELL_TIMEOUT_NS = 5_000_000_000
comptime WSTAGE = (768 << 20) if IS_35B else (512 << 20)
comptime NATT = NL // 4
comptime MEM_SNAPS = 7
comptime Y_Z = 8192 if IS_35B else 10240
comptime Y_BETA = 12288 if IS_35B else 16384
comptime Y_ALPHA = 12320 if IS_35B else 16432
comptime Y_K = NQ * 2 * HD
comptime Y_IDX = Y_K + 2 * NKV * HD
comptime Y_SG = 12800
comptime Y_SU = Y_SG + FF
comptime Y_SD = Y_SU + FF
comptime YW = max(12384 if IS_35B else 16480, Y_SD + H)
comptime SM_GTS = 0
comptime SMW = 16
comptime PF_R = 4
comptime QS = 64
comptime SMAX = 8
comptime MTP_L = NL
comptime Q8_BYTES = 34
comptime Q4_BYTES = 18
comptime Q4K_BYTES = 144
comptime STG_TAB = 3 * NE * 8
comptime ATT_G_MIN = 8
comptime AM_NB = 64
comptime COUNT_DISPATCH = get_defined_int["Q4X_COUNT_DISPATCH", 0]() != 0
comptime LOGDE = get_defined_int["Q4X_LOG_DRAFT_EXPERTS", 0]() != 0
comptime DOV_W = 9
comptime PBIG = 1 << 62

comptime Vec = List[Float32]
comptime FPtr = MutPointer[Scalar[f32], MutAnyOrigin]
comptime BPtr = MutPointer[Scalar[u8], MutAnyOrigin]
comptime HPtr = MutPointer[Scalar[bf16], MutAnyOrigin]
comptime IPtr = MutPointer[Scalar[i32], MutAnyOrigin]
comptime LPtr = MutPointer[Scalar[i64], MutAnyOrigin]
comptime WPtr = MutPointer[Scalar[DType.uint16], MutAnyOrigin]


def _pos(r: Int) -> Int:
    return r


def _pos(r: Optional[Int]) -> Int:
    return r.or_else(-1)


def zeros(n: Int) -> Vec:
    return Vec(length=n, fill=0)


def rms_scale(x: Vec, off: Int, n: Int) -> Float32:
    var s = Float64(0)
    for i in range(n):
        s += Float64(x[off + i]) * Float64(x[off + i])
    return 1 / sqrt(Float32(s / Float64(n)) + EPS)


def vsum(x: Vec) -> Float64:
    var s = Float64(0)
    for v in x:
        s += Float64(v)
    return s


struct FullPromptSlot(Copyable, Movable):
    var toks: List[Int]
    var convs: List[Float32]
    var sds: List[Float32]
    var hists: List[Float32]
    var k: List[Float32]
    var v: List[Float32]
    var lg: List[Float32]

    def __init__(out self):
        self.toks = List[Int]()
        self.convs = List[Float32]()
        self.sds = List[Float32]()
        self.hists = List[Float32]()
        self.k = List[Float32]()
        self.v = List[Float32]()
        self.lg = List[Float32]()


def st_offsets(hdr: String, key: String) raises -> Tuple[Int, Int]:
    var pat = "\"" + key + "\""
    var pos = hdr.find(pat)
    if pos < 0:
        raise Error("q4x: loop adapter missing tensor " + key)
    var doff = hdr.find("\"data_offsets\"", pos)
    if doff < 0:
        raise Error("q4x: loop adapter missing data_offsets for " + key)
    var lb = hdr.find("[", doff)
    var cm = hdr.find(",", lb + 1)
    var rb = hdr.find("]", cm + 1)
    if lb < 0 or cm < 0 or rb < 0:
        raise Error("q4x: loop adapter invalid data_offsets for " + key)
    var s = Int(String(hdr[byte=lb + 1:cm]).strip())
    var e = Int(String(hdr[byte=cm + 1:rb]).strip())
    return (s, e)


struct Q4X:
    var ix: ShardIndex
    var ctx: DeviceContext
    var wd: DeviceBuffer[u8]
    var woff: Dict[String, Int]
    var fd: DeviceBuffer[f32]
    var foff: Dict[String, Int]
    var yh: HostBuffer[f32]
    var hh: HostBuffer[f32]
    var xh: HostBuffer[bf16]
    var eh: HostBuffer[u8]
    var ev: HostBuffer[u8]
    var ebase: Int
    var zc: Bool
    var mpc: List[DeviceContext]
    var mpe: List[DeviceEvent]
    var mpu: List[Bool]
    var mpn: Int
    var devarg: Bool
    var ec: DeviceBuffer[u8]
    var ztab: DeviceBuffer[i64]
    var wtsb: DeviceBuffer[f32]
    var kbias: DeviceBuffer[f32]
    var keepon: Bool
    var bell: Int
    var seq: Int32
    var slot: Int
    var slot_of: Dict[Int, Int]
    var slot_key: List[Int]
    var slot_ref: List[Bool]
    var slot_epoch: List[Int32]
    var free_slots: List[Int]
    var hand: Int
    var misses: Int
    var ebytes: Int
    var warmed: Int
    var warm_path: String
    var tr: FileHandle
    var tron: Bool
    var dov_d: List[Int]
    var dov_p: List[Int]
    var dov_s: List[Int]
    var dov_v: Bool
    var dov_live: Bool
    var mtr: FileHandle
    var mtron: Bool
    var mtround: Int
    var mstep: Int
    var mverify: Bool
    var pf: Bool
    var cap: Int
    var T: Int
    var S: Int
    var kv0: Int
    var ndt: Int
    var rb: DeviceBuffer[f32]
    var xnb: DeviceBuffer[f32]
    var curb: DeviceBuffer[f32]
    var injb: DeviceBuffer[f32]
    var smb: DeviceBuffer[f32]
    var yb: DeviceBuffer[f32]
    var iob: DeviceBuffer[f32]
    var qb: DeviceBuffer[f32]
    var gb: DeviceBuffer[f32]
    var scd: DeviceBuffer[f32]
    var lgd: DeviceBuffer[f32]
    var xxn: DeviceBuffer[bf16]
    var xlo: DeviceBuffer[bf16]
    var xcur: DeviceBuffer[bf16]
    var xo: DeviceBuffer[bf16]
    var xexp: DeviceBuffer[bf16]
    var xsh: DeviceBuffer[bf16]
    var yeu: DeviceBuffer[f32]
    var ydn: DeviceBuffer[f32]
    var selb: DeviceBuffer[i32]
    var slot_table_d: DeviceBuffer[i32]
    var slot_table_h: HostBuffer[i32]
    var sel_slots_d: DeviceBuffer[i32]
    var miss_flag_d: DeviceBuffer[i32]
    var selh: HostBuffer[i32]
    var dtd: DeviceBuffer[i32]
    var dth: HostBuffer[i32]
    var t1d: DeviceBuffer[i32]
    var idsd: DeviceBuffer[i32]
    var idsh: HostBuffer[i32]
    var sstd: DeviceBuffer[i32]
    var ssth: HostBuffer[i32]
    var seqsd: DeviceBuffer[i32]
    var seqsh: HostBuffer[i32]
    var convs: DeviceBuffer[f32]
    var sds: DeviceBuffer[f32]
    var hists: DeviceBuffer[f32]
    var histd: DeviceBuffer[f32]
    var convd: DeviceBuffer[f32]
    var sd: DeviceBuffer[f32]
    var kcd: DeviceBuffer[f32]
    var vcd: DeviceBuffer[f32]
    var kcd16: DeviceBuffer[bf16]
    var vcd16: DeviceBuffer[bf16]
    var kvq: Int
    var ikrd: DeviceBuffer[f32]
    var ikh: HostBuffer[f32]
    var idxw: Int
    var attsplit: Int
    var vish: HostBuffer[u8]
    var visd: DeviceBuffer[u8]
    var kvmax: Int
    var ikr: List[Vec]
    var ipool: List[Vec]
    var toks: List[Int]
    var vin: Vec
    # P3 in-process prefix reuse (state_save/state_load="__mem__").
    # Recurrent state is snapshot/restored (snap_* below); KV stays in place.
    var mem_ok: Bool
    var mem_toks: List[Int]
    var mem_kv0: Int
    var mem_rc: Int
    # Recurrent-state snapshots (histd/convd/sd hold only the latest state): host copies per token position.
    var snap_pos: List[Int]
    var snap_rc: List[Int]
    var snap_keep: List[Int]
    var snap_h: List[HostBuffer[f32]]
    var snap_c: List[HostBuffer[f32]]
    var snap_s: List[HostBuffer[f32]]
    var full_mem_on: Bool
    var full_dirty: Bool
    var full_slots: List[FullPromptSlot]
    var full_ngdn: Int
    var kv_stage: HostBuffer[f32]
    var full_stage_c: HostBuffer[f32]
    var full_stage_s: HostBuffer[f32]
    var full_stage_h: HostBuffer[f32]
    var hn: Int
    var cn: Int
    var sn_: Int
    var dump: Bool
    var psync: Bool
    var pending: Bool
    var prof: List[Int]
    var hid: FileHandle
    var hidon: Bool
    var hidf32: Bool
    var hidpath: String
    var hidn: Int
    var hidtail: Int
    var att: FileHandle
    var atton: Bool
    var atttail: Int
    var attn: Int
    var rw: Int
    var rc: Int
    var spec: Int
    var loop_depth: Int
    var loop_loaded: Bool
    var loop_mix_on: Bool
    var loop_mix_device: Bool
    var loop_pass_banks: Bool
    var loop_log: Bool
    var loop_act_logged: Bool
    var loop_calls: Int
    var cur_pass: Int
    var loop_f32: DeviceBuffer[f32]
    var loop_bf16: DeviceBuffer[bf16]
    var loop_anchor: DeviceBuffer[f32]
    var loop_sprev: DeviceBuffer[f32]
    var loop_cat: DeviceBuffer[f32]
    var loop_mid: DeviceBuffer[f32]
    var loop_delta: DeviceBuffer[f32]
    var loop_rms_a: DeviceBuffer[f32]
    var loop_rms_ns: DeviceBuffer[f32]
    var mtp: Bool
    var dflash_pack: String
    var dflash_on: Bool
    var dflash_taps: DeviceBuffer[f32]
    var dflash_tap_rows: Int
    var df: List[DFlash]
    var mexp: DeviceBuffer[u8]
    var mgs: Int
    var mds: Int
    var mtab: DeviceBuffer[i64]
    var mtiles: DeviceBuffer[i32]
    var mxmap: DeviceBuffer[i32]
    var mymap: DeviceBuffer[i32]
    var xeh: DeviceBuffer[bf16]
    var ehtd: DeviceBuffer[i32]
    var ehth: HostBuffer[i32]
    var vtd: DeviceBuffer[i32]
    var vids: DeviceBuffer[i32]
    var vprob: DeviceBuffer[f32]
    var vidh: HostBuffer[i32]
    var vprh: HostBuffer[f32]
    var keep: List[Int]
    var mcap: Int
    var stgh: HostBuffer[u8]
    var stgd: DeviceBuffer[u8]
    var frows: Dict[String, Int]
    var cpumax: Int
    var cpuy: HostBuffer[f32]
    var cpus: HostBuffer[f32]
    var cpun: Int
    var fskip: Dict[String, Int]
    var ehoff: List[Int]
    var v4off: List[Int]
    var amp: DeviceBuffer[f32]
    var dvoc: Int
    var dc: Dict[String, Int]
    var dn: Int
    var role: String
    var nofuse: Bool
    var pend_ffn: Bool
    var paged: Bool
    var force_slow: Bool
    var nosync: Bool
    var xp: List[XPack]
    var ring: List[XRing]
    var pg: List[XPager]
    var rp: HostBuffer[u8]
    var rpa: Int
    var pdone: Int
    var victims: Bool
    var pchk: Bool
    var prof_path: String
    var pc: List[Int]
    var ple_pf: Bool
    var pos3d: DeviceBuffer[i32]
    var pos3h: HostBuffer[i32]
    var vis_on: Bool
    var imgmap: List[Int]
    var imgrows: List[Vec]

    def __init__(out self, shard: String) raises:
        self.ix = ShardIndex(shard)
        self.keep = List[Int]()
        var def_spec = IS_35B and getenv("BARO_SERVE", "") != "1" and not env_on("Q4X_STDIN") and not env_on("Q4X_PREFILL") and Int(getenv("Q4X_SOFT", "0")) == 0 and not env_on("Q4X_VEC") and not env_on("Q4X_DUMP")
        self.spec = Int(getenv("Q4X_SPEC", "3" if def_spec else "0"))
        var def_loop_dir = "/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter" if IS_35B else ""
        var loop_dir = getenv("Q4X_LOOP_DIR", def_loop_dir)
        self.loop_loaded = loop_dir != "" and exists(loop_dir + "/loop_adapter_mlx.safetensors")
        self.loop_depth = Int(getenv("Q4X_LOOP_DEPTH", "1" if (IS_35B and self.loop_loaded) else "1"))
        self.loop_mix_on = self.loop_loaded and getenv("Q4X_LOOP_MIX", "1" if IS_35B else "0") == "1"
        self.loop_mix_device = self.loop_mix_on and getenv("Q4X_LOOP_MIX_DEVICE", "1") == "1"
        self.loop_pass_banks = getenv("Q4X_LOOP_PASS_BANKS", "1" if (IS_35B and self.loop_depth > 1) else "0") == "1"
        self.loop_log = getenv("Q4X_LOOP_LOG", "1") != "0"
        self.loop_act_logged = False
        self.loop_calls = 0
        var loop_required = IS_35B and getenv("Q4X_LOOP_REQUIRED", "1") != "0"
        if loop_required and not self.loop_loaded:
            raise Error("q4x: loop adapter missing (Q4X_LOOP_DIR=" + loop_dir + " needs loop_adapter_mlx.safetensors); set Q4X_LOOP_REQUIRED=0 to opt out")
        if loop_required and not self.loop_mix_on:
            raise Error("q4x: Q4X_LOOP_MIX must resolve on for the 35B loop adapter; set Q4X_LOOP_REQUIRED=0 to opt out")
        if IS_35B and self.loop_loaded:
            var expected_sha = getenv("Q4X_LOOP_SHA256", "0ea469a73beed5b4efbe1e629bbd96318e6579055a1c185bcc147655f352cddc")
            if expected_sha != "off":
                var got_sha = sha256_hex(loop_dir + "/loop_adapter_mlx.safetensors")
                if got_sha != expected_sha:
                    raise Error("q4x: loop adapter sha256 mismatch: got " + got_sha + " want " + expected_sha + "; set Q4X_LOOP_SHA256=off only for a deliberate adapter experiment")
        self.cur_pass = 0
        var mpath = getenv("Q4X_MTP", shard if (IS_35B and self.spec > 0) else "")
        self.mtp = mpath != ""
        self.dflash_pack = getenv("Q4X_DFLASH_PACK", "")
        self.dflash_on = not RT_CUDA and self.dflash_pack != "" and getenv("Q4X_DFLASH", "0") == "1"
        if RT_CUDA and self.dflash_pack != "" and getenv("Q4X_DFLASH", "0") == "1":
            raise Error("q4x: DFlash2 is not supported on CUDA")
        var max_drafts = NE // TOPK - 1
        if self.spec < 0 or self.spec > max_drafts:
            raise Error("q4x: Q4X_SPEC must be in [0, " + String(max_drafts) + "]")
        if self.spec > 0 and not self.mtp and not self.dflash_on:
            raise Error("q4x: Q4X_SPEC needs the MTP head (Q4X_MTP=path)")
        self.dvoc = min(Int(getenv("Q4X_DRAFT_VOCAB", "65536")), VOCAB)
        if self.mtp and self.dvoc < 1:
            raise Error("q4x: Q4X_DRAFT_VOCAB must be >= 1")
        if self.mtp:
            if mpath != shard:
                self.ix.add_file(mpath, "blk." + String(MTP_L) + ".")
            for nm in ["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"]:
                var key = "blk." + String(MTP_L) + "." + nm
                var r = self.ix[key]
                if r.gtype != 0:
                    continue
                var nel = r.nbytes // 4
                var hb = alloc[UInt16](nel)
                var src = FPtr(unsafe_from_address=r.addr)
                for i in range(nel):
                    hb[i] = bitcast[DType.uint16, 1](SIMD[bf16, 1](src[i].cast[bf16]()))[0]
                self.keep.append(Int(hb))
                self.ix.t[key] = TensorRef(Int(hb), nel * 2, 30, r.dims.copy(), r.shard, 0)
        # A GGUF may store the router, the hyper-connection inject and the SSM alpha/beta projections as F32 (UD-IQ1_M does;
        # the GSQ Q2_0 file had BF16). Default: fmv runs them as stored (amar_q4x_fmv32). Q4X_F2B=1 rounds them to BF16 on
        # load instead (the first fix; it failed the agreement gate against llama.cpp, 95.31% vs control 98.44%).
        var f2b = List[String]()
        for e in self.ix.t.items():
            if getenv("Q4X_F2B", "") == "1" and e.value.gtype == 0 and (e.key.endswith("ffn_gate_inp.weight") or e.key.endswith("ffn_gate_inp_shexp.weight") or e.key.endswith("_inject.weight") or e.key.endswith("ssm_alpha.weight") or e.key.endswith("ssm_beta.weight")):
                f2b.append(e.key)
        for key in f2b:
            var r = self.ix[key]
            var nel = r.nbytes // 4
            var hb = alloc[UInt16](nel)
            var src = FPtr(unsafe_from_address=r.addr)
            for i in range(nel):
                hb[i] = bitcast[DType.uint16, 1](SIMD[bf16, 1](src[i].cast[bf16]()))[0]
            self.keep.append(Int(hb))
            self.ix.t[key] = TensorRef(Int(hb), nel * 2, 30, r.dims.copy(), r.shard, 0)
        if len(f2b) > 0:
            print("q4x: F32 -> BF16 on load:", len(f2b), "tensors (router, inject, ssm alpha/beta)")
        self.rw = self.spec + 2 if self.spec > 0 else 1
        self.rc = 0
        var g = self.ix.gguf.ints.copy()
        var ga = self.ix.gguf.int_arrays.copy()
        # The 35B GGUF counts its embedded prediction head in block_count.
        var stored_blocks = NL + 1 if IS_35B else NL
        if IS_35B and g.get("qwen4exp.nextn_predict_layers", 0) != 1:
            raise Error("q4x: expected one embedded prediction block")
        if g.get("qwen4exp.embedding_length", 0) != H or g.get("qwen4exp.block_count", 0) != stored_blocks or g.get("qwen4exp.expert_count", 0) != NE or g.get("qwen4exp.expert_used_count", 0) != TOPK or g.get("qwen4exp.hyper_connection.count", 0) != HC or g.get("qwen4exp.ssm.time_step_rank", 0) != SV or g.get("qwen4exp.ssm.group_count", 0) != SK:
            raise Error("q4x: GGUF shapes differ from the compiled qwen4exp shapes; check that this binary's Q4X_35B build flag matches the model")
        comptime assert HC > 1, "q4x: hyper_connection.count must be > 1"
        if g.get("qwen4exp.hyper_connection.low_rank", 0) <= 0:
            raise Error("q4x: invalid hyper_connection metadata")
        if g.get("qwen4exp.ssm.conv_kernel", 0) <= 0 or g.get("qwen4exp.ssm.inner_size", 0) <= 0 or g.get("qwen4exp.ssm.state_size", 0) <= 0:
            raise Error("q4x: invalid ssm metadata (conv_kernel, inner_size, state_size must be > 0)")
        var idx_top_k = g.get("qwen4exp.attention.indexer.top_k", 0)
        if g.get("qwen4exp.attention.indexer.head_count", 0) != IDX_H or g.get("qwen4exp.attention.indexer.key_length", 0) != IDX_D or idx_top_k <= 0:
            raise Error("q4x: invalid indexer metadata")
        comptime assert IDX_R > 1, "q4x: QSA compress_ratio must be > 1"
        if idx_top_k % IDX_R != 0:
            raise Error("q4x: QSA compress_ratio must divide indexer.top_k")
        if "qwen4exp.attention.compress_ratios" in ga:
            for r in ga["qwen4exp.attention.compress_ratios"]:
                if r != 0 and r != IDX_R:
                    raise Error("q4x: QSA layers must share compress_ratio=" + String(IDX_R))
        if "qwen4exp.ple.layers" in ga and len(ga["qwen4exp.ple.layers"]) > 0:
            var ple_layers = ga["qwen4exp.ple.layers"].copy()
            if len(ple_layers) != 1 or ple_layers[0] < 0 or ple_layers[0] >= stored_blocks:
                raise Error("q4x: invalid ple.layers (expected 1 in-range layer)")
            var ple_ngram = g.get("qwen4exp.ple.ngram_size", 0)
            var ple_hpn = g.get("qwen4exp.ple.heads_per_ngram", 0)
            var ple_n_heads = (ple_ngram - 1) * ple_hpn
            if g.get("qwen4exp.ple.conv_kernel", 0) <= 0 or g.get("qwen4exp.embedding_length_per_layer_input", 0) <= 0 or ple_ngram < 2 or ple_n_heads <= 0:
                raise Error("q4x: invalid ple metadata")
            if len(ga.get("qwen4exp.ple.layer_multipliers", List[Int]())) < ple_ngram or len(ga.get("qwen4exp.ple.head_offsets", List[Int]())) < ple_n_heads or len(ga.get("qwen4exp.ple.head_vocab_sizes", List[Int]())) < ple_n_heads:
                raise Error("q4x: ple array lengths smaller than required")
        _ = setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT", "2", False)
        self.ctx = DeviceContext()
        self.loop_f32 = self.ctx.enqueue_create_buffer[f32](26 * HCD if self.loop_loaded else 1)
        self.loop_bf16 = self.ctx.enqueue_create_buffer[bf16](11534336 if self.loop_loaded else 1)
        if self.loop_loaded:
            var st_path = loop_dir + "/loop_adapter_mlx.safetensors"
            with open(st_path, "r") as f:
                var hdr_len_bytes = f.read_bytes(8)
                var hlen = Int(hdr_len_bytes[0]) | (Int(hdr_len_bytes[1]) << 8) | (Int(hdr_len_bytes[2]) << 16) | (Int(hdr_len_bytes[3]) << 24)
                var hdr_bytes = f.read_bytes(hlen)
                var hdr = String(unsafe_from_utf8=hdr_bytes)
                var raw = f.read_bytes()
                var rp = raw.unsafe_ptr()
                var f32_keys: List[String] = [
                    "workspace_entry.norm_a.weight",
                    "workspace_entry.norm_s.weight",
                    "mixer.15.norm.weight",
                    "mixer.19.norm.weight",
                    "mixer.23.norm.weight",
                    "mixer.27.norm.weight",
                ]
                for p in range(1, 3):
                    var ps = "pass." + String(p) + "."
                    f32_keys.append(ps + "workspace_entry.gs_tanh")
                    f32_keys.append(ps + "workspace_entry.gm")
                    for ms in ["15", "19", "23", "27"]:
                        f32_keys.append(ps + "mixer." + ms + ".gamma")
                        f32_keys.append(ps + "mixer." + ms + ".one_plus_dkappa")
                var hbf32 = self.ctx.enqueue_create_host_buffer[f32](26 * HCD)
                var dst32 = hbf32.unsafe_ptr().unsafe_bitcast[UInt8]()
                for slot in range(len(f32_keys)):
                    var off = st_offsets(hdr, f32_keys[slot])
                    var nb = off[1] - off[0]
                    if nb != HCD * 4:
                        raise Error("q4x: loop tensor " + f32_keys[slot] + " unexpected byte size " + String(nb))
                    var doff = slot * HCD * 4
                    for i in range(nb):
                        dst32[doff + i] = rp[off[0] + i]
                self.ctx.enqueue_copy(dst_buf=self.loop_f32, src_buf=hbf32)
                var bf16_keys: List[String] = [
                    "workspace_entry.entry_a_t",
                    "workspace_entry.entry_b_t",
                    "mixer.15.mix_a_t",
                    "mixer.15.mix_b_t",
                    "mixer.19.mix_a_t",
                    "mixer.19.mix_b_t",
                    "mixer.23.mix_a_t",
                    "mixer.23.mix_b_t",
                    "mixer.27.mix_a_t",
                    "mixer.27.mix_b_t",
                ]
                var hbbf16 = self.ctx.enqueue_create_host_buffer[bf16](11534336)
                var dst16 = hbbf16.unsafe_ptr().unsafe_bitcast[UInt8]()
                var cur16 = 0
                for k_i in range(len(bf16_keys)):
                    var off = st_offsets(hdr, bf16_keys[k_i])
                    var nb = off[1] - off[0]
                    for i in range(nb):
                        dst16[cur16 + i] = rp[off[0] + i]
                    cur16 += nb
                if cur16 != 11534336 * 2:
                    raise Error("q4x: loop bf16 total byte mismatch " + String(cur16))
                self.ctx.enqueue_copy(dst_buf=self.loop_bf16, src_buf=hbbf16)
                self.ctx.synchronize()
            print("q4x: loop adapter loaded", st_path, "depth", self.loop_depth, "pass_banks", 1 if self.loop_pass_banks else 0)
        self.slot = 0
        for il in range(NL):
            var q = "blk." + String(il) + "."
            var eb = ggml_row_bytes(self.ix[q + "ffn_gate_exps.weight"].gtype, H) * FF + ggml_row_bytes(self.ix[q + "ffn_up_exps.weight"].gtype, H) * FF + ggml_row_bytes(self.ix[q + "ffn_down_exps.weight"].gtype, FF) * H
            self.slot = max(self.slot, (eb + 255) // 256 * 256)
        self.woff = Dict[String, Int]()
        self.foff = Dict[String, Int]()
        self.frows = Dict[String, Int]()
        self.fskip = Dict[String, Int]()
        var total = 0
        var ftotal = 0
        for il in range(NL):
            var q = "blk." + String(il) + "."
            var runs = List[List[String]]()
            runs.append([q + "attn_qkv.weight", q + "attn_gate.weight"])
            runs.append([q + "attn_q.weight", q + "attn_k.weight", q + "attn_v.weight"])
            runs.append([q + "ffn_gate_shexp.weight", q + "ffn_up_shexp.weight"])
            for run in runs:
                var j = 0
                while j < len(run):
                    if run[j] not in self.ix.t:
                        j += 1
                        continue
                    var head = self.ix[run[j]]
                    var e = j + 1
                    var n = head.dims[1]
                    var off = total
                    self.woff[run[j]] = off
                    off += head.nbytes
                    while e < len(run) and run[e] in self.ix.t and self.ix[run[e]].gtype == head.gtype and self.ix[run[e]].dims[0] == head.dims[0]:
                        self.woff[run[e]] = off
                        self.fskip[run[e]] = 1
                        off += self.ix[run[e]].nbytes
                        n += self.ix[run[e]].dims[1]
                        e += 1
                    self.frows[run[j]] = n
                    total = (off + 255) // 256 * 256
                    j = e
        for e in self.ix.t.items():
            if e.key in self.woff:
                continue
            if IS_35B and not self.mtp and e.key.startswith("blk." + String(MTP_L) + "."):
                continue
            if self.dense_gpu(e.key, e.value):
                self.woff[e.key] = total
                total += (e.value.nbytes + 255) // 256 * 256
            elif e.value.gtype == 0 or self.dev_f32(e.key):
                self.foff[e.key] = ftotal
                ftotal += (e.value.nbytes // (4 if e.value.gtype == 0 else 2) + 63) // 64 * 64
        print("q4x: dense on device", total, "bytes,", len(self.woff), "tensors; f32", ftotal * 4, "bytes,", len(self.foff), "tensors")
        self.wd = self.ctx.enqueue_create_buffer[u8](total)
        self.fd = self.ctx.enqueue_create_buffer[f32](ftotal)
        var stage = self.ctx.enqueue_create_host_buffer[u8](WSTAGE)
        for e in self.woff.items():
            var r = self.ix[e.key]
            var copied = 0
            while copied < r.nbytes:
                var chunk = r.nbytes - copied
                if chunk > WSTAGE:
                    chunk = WSTAGE
                _ = external_call["memcpy", Int](Int(stage.unsafe_ptr()), r.addr + copied, chunk)
                self.ctx.enqueue_copy(dst_buf=self.wd.create_sub_buffer[u8](e.value + copied, chunk), src_buf=stage.create_sub_buffer[u8](0, chunk))
                self.ctx.synchronize()
                copied += chunk
        var fstage = self.ctx.enqueue_create_host_buffer[f32](ftotal)
        var fs = fstage.unsafe_ptr()
        for e in self.foff.items():
            var r = self.ix[e.key]
            if r.gtype == 0:
                _ = external_call["memcpy", Int](Int(fs) + 4 * e.value, r.addr, r.nbytes)
            else:
                var src = WPtr(unsafe_from_address=r.addr)
                for i in range(r.nbytes // 2):
                    if r.gtype == 30:
                        fs[e.value + i] = bitcast[f32, 1](SIMD[DType.uint32, 1](UInt32(src[i]) << 16))[0]
                    else:
                        fs[e.value + i] = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](src[i])).cast[f32]()[0]
        self.ctx.enqueue_copy(dst_buf=self.fd, src_buf=fstage)
        self.ctx.synchronize()
        self.kvmax = Int(getenv("Q4X_TMAX", "8192"))
        var kvq = getenv("Q4X_KV_QUANT", "0")
        if kvq == "1":
            kvq = "bf16"
        if kvq == "int8":
            kvq = "q8_0"
        if kvq == "" or kvq == "0":
            kvq = "f32"
        if kvq != "f32" and kvq != "bf16" and kvq != "q8_0" and kvq != "kbf16" and kvq != "vbf16":
            raise Error("q4x: unknown Q4X_KV_QUANT=" + kvq + " (use f32|bf16|q8_0|kbf16|vbf16)")
        # P0/P1 gate: non-f32 requires explicit ack; q8_0 not implemented.
        if kvq == "q8_0":
            raise Error("q4x: Q4X_KV_QUANT=q8_0 not implemented yet (P2); use f32|bf16|kbf16|vbf16")
        if (kvq == "bf16" or kvq == "kbf16" or kvq == "vbf16") and getenv("Q4X_KV_QUANT_ACK", "") != "PARITY_GATE_PENDING":
            raise Error("q4x: Q4X_KV_QUANT=" + kvq + " gated; set Q4X_KV_QUANT_ACK=PARITY_GATE_PENDING only for bench/q4x-35b-check.sh gate runs")
        # 0=f32, 1=bf16 both, 2=k bf16 only, 3=v bf16 only
        self.kvq = 0
        if kvq == "bf16":
            self.kvq = 1
        if kvq == "kbf16":
            self.kvq = 2
        if kvq == "vbf16":
            self.kvq = 3
        if self.loop_pass_banks and self.loop_depth > 1:
            if self.kvq != 0:
                raise Error("q4x: Q4X_LOOP_PASS_BANKS=1 requires f32 KV cache (Q4X_KV_QUANT=f32)")
            if self.spec > 0 or self.dflash_on or self.mtp:
                raise Error("q4x: Q4X_LOOP_PASS_BANKS=1 requires Q4X_SPEC=0 (no spec/dflash/mtp)")
            if env_on("Q4X_SPARSE"):
                raise Error("q4x: Q4X_LOOP_PASS_BANKS=1 requires dense f32 (unset Q4X_SPARSE)")
        self.pf = env_on("Q4X_PREFILL")
        var serve_cap = self.spec + 1
        if getenv("BARO_SERVE", "") == "1":
            var chunk_env = Int(getenv("Q4X_CHUNK", "0"))
            if chunk_env == 0:
                chunk_env = 1024
            serve_cap = max(serve_cap, min(self.kvmax, chunk_env))
        self.cap = min(self.kvmax, Int(getenv("Q4X_CHUNK", String(self.kvmax)))) if self.pf else serve_cap
        var cap = self.cap
        var sm = SMAX if self.pf else 1
        self.T = 0
        self.S = 1
        self.kv0 = 0
        self.ndt = 0
        self.vis_on = False
        self.imgmap = List[Int]()
        self.imgrows = List[Vec]()
        self.yh = self.ctx.enqueue_create_host_buffer[f32](YMAX)
        self.hh = self.ctx.enqueue_create_host_buffer[f32](cap * H)
        self.xh = self.ctx.enqueue_create_host_buffer[bf16](cap * H)
        self.eh = self.ctx.enqueue_create_host_buffer[u8](ESTAGE)
        self.rb = self.ctx.enqueue_create_buffer[f32](cap * HCD)
        self.xnb = self.ctx.enqueue_create_buffer[f32](cap * HCD)
        self.curb = self.ctx.enqueue_create_buffer[f32](cap * H)
        self.injb = self.ctx.enqueue_create_buffer[f32](cap * HC)
        self.smb = self.ctx.enqueue_create_buffer[f32](cap * SMW)
        self.yb = self.ctx.enqueue_create_buffer[f32](cap * YW)
        self.iob = self.ctx.enqueue_create_buffer[f32](cap * IO_N)
        self.qb = self.ctx.enqueue_create_buffer[f32](QS * NQ * HD)
        self.gb = self.ctx.enqueue_create_buffer[f32](QS * NQ * HD)
        self.scd = self.ctx.enqueue_create_buffer[f32](QS * NQ * self.kvmax)
        self.mcap = self.spec + 1
        if self.dflash_on and self.mcap < 8:
            self.mcap = 8
        self.lgd = self.ctx.enqueue_create_buffer[f32](self.mcap * VOCAB)
        self.xxn = self.ctx.enqueue_create_buffer[bf16](cap * HCD)
        self.xlo = self.ctx.enqueue_create_buffer[bf16](cap * H)
        self.xcur = self.ctx.enqueue_create_buffer[bf16](cap * H)
        self.xo = self.ctx.enqueue_create_buffer[bf16](cap * OD)
        self.xexp = self.ctx.enqueue_create_buffer[bf16](cap * TOPK * FF)
        self.xsh = self.ctx.enqueue_create_buffer[bf16](cap * FF)
        self.yeu = self.ctx.enqueue_create_buffer[f32](cap * TOPK * 2 * FF)
        self.ydn = self.ctx.enqueue_create_buffer[f32](cap * TOPK * H)
        self.selb = self.ctx.enqueue_create_buffer[i32](cap * Q4X_SEL)
        self.slot_table_d = self.ctx.enqueue_create_buffer[i32](NL * NE)
        self.slot_table_h = self.ctx.enqueue_create_host_buffer[i32](NL * NE)
        for i in range(NL * NE):
            self.slot_table_h[i] = Int32(-1)
        self.ctx.enqueue_copy(dst_buf=self.slot_table_d, src_buf=self.slot_table_h)
        self.sel_slots_d = self.ctx.enqueue_create_buffer[i32](cap * TOPK)
        self.miss_flag_d = self.ctx.enqueue_create_buffer[i32](2)
        self.selh = self.ctx.enqueue_create_host_buffer[i32](cap * Q4X_SEL)
        self.wtsb = self.ctx.enqueue_create_buffer[f32](cap * TOPK)
        self.dtd = self.ctx.enqueue_create_buffer[i32](4 * cap)
        self.dth = self.ctx.enqueue_create_host_buffer[i32](4 * cap)
        self.t1d = self.ctx.enqueue_create_buffer[i32](4)
        self.idsd = self.ctx.enqueue_create_buffer[i32](cap)
        self.idsh = self.ctx.enqueue_create_host_buffer[i32](cap)
        self.sstd = self.ctx.enqueue_create_buffer[i32](cap)
        self.ssth = self.ctx.enqueue_create_host_buffer[i32](cap)
        self.pos3d = self.ctx.enqueue_create_buffer[i32](3 * self.kvmax)
        self.pos3h = self.ctx.enqueue_create_host_buffer[i32](3 * self.kvmax)
        self.seqsd = self.ctx.enqueue_create_buffer[i32](2 * sm)
        self.seqsh = self.ctx.enqueue_create_host_buffer[i32](2 * sm)
        self.convs = self.ctx.enqueue_create_buffer[f32](sm * 3 * CONV_CH)
        self.sds = self.ctx.enqueue_create_buffer[f32](sm * SV * SD * SD)
        self.hists = self.ctx.enqueue_create_buffer[f32](sm * PLE_HIST * HCD)
        var elo = 0
        var ehi = 0
        for e in self.ix.t.items():
            if e.key.endswith("_exps.weight") and not e.key.startswith("blk." + String(MTP_L) + "."):
                if elo == 0 or e.value.addr < elo:
                    elo = e.value.addr
                ehi = max(ehi, e.value.addr + e.value.nbytes)
        elo = elo // 4096 * 4096
        ehi = (ehi + 4095) // 4096 * 4096
        self.ebase = elo
        self.zc = False
        self.mpc = List[DeviceContext]()
        self.mpe = List[DeviceEvent]()
        self.mpu = List[Bool]()
        self.mpn = 0
        self.devarg = getenv("Q4X_DEVARG", "1" if IS_35B else "") not in ["", "0"]
        print("q4x: devarg", 1 if self.devarg else 0)
        var ppath = getenv("Q4X_PACK", "")
        self.paged = ppath != ""
        self.force_slow = env_on("Q4X_SLOW")
        self.nosync = env_on("Q4X_NOSYNC")
        if not self.paged and getenv("Q4X_PREFAULT", "1") != "0":
            _ = external_call["madvise", Int32](elo, ehi - elo, Int32(22))
        if not self.paged and getenv("Q4X_ZC", "0" if RT_CUDA else "1") != "0":
            var lib = rt_lib()
            var rc = lib.get_function[Int32](rt_name("hipHostRegister"))(elo, ehi - elo, rt_host_register_flags(UInt32(0x0A)))
            self.zc = rc == 0
            if rc != 0:
                print("q4x: hipHostRegister of the expert region rc", rc, ": misses go through the staging memcpy")
        for _ in range(Int(getenv("Q4X_MISSPAR", "0")) if self.zc else 0):
            _ = self.ctx.create_stream()
            self.mpc.append(self.ctx.select_stream(self.ctx.num_streams() - 1))
            self.mpe.append(self.ctx.create_event())
            self.mpu.append(False)
        print("q4x: misspar", len(self.mpc), "streams")
        if self.zc:
            self.ev = HostBuffer[u8](self.ctx, MutPointer[Scalar[u8], MutUntrackedOrigin](unsafe_from_address=elo), ehi - elo, owning=False)
        else:
            if not self.paged:
                _ = external_call["madvise", Int32](elo, ehi - elo, Int32(3))
            self.ev = HostBuffer[u8](self.ctx, MutPointer[Scalar[u8], MutUntrackedOrigin](unsafe_from_address=Int(self.eh.unsafe_ptr())), 1, owning=False)
        print("q4x: expert source", "paged pack " + ppath if self.paged else ("registered mmap" if self.zc else "page cache + staging memcpy (madvise WILLNEED)"), (ehi - elo) >> 20, "MB")
        self.cpumax = Int(getenv("Q4X_CPUMISS", "0"))
        self.cpun = 0
        self.cpuy = self.ctx.enqueue_create_host_buffer[f32](max(cap * TOPK * H, 1) if self.cpumax > 0 else 1)
        self.cpus = self.ctx.enqueue_create_host_buffer[f32](max(cap * TOPK * (H + 2 * FF), 1) if self.cpumax > 0 else 1)
        var stg = STG_TAB + 8 * cap * TOPK + 16 * (cap * TOPK + NE)
        self.stgh = self.ctx.enqueue_create_host_buffer[u8](stg)
        self.stgd = self.ctx.enqueue_create_buffer[u8](stg)
        self.ztab = self.ctx.enqueue_create_buffer[i64](1)
        self.ztab.enqueue_fill(0)
        self.bell = Self.hip_coherent(4096)
        self.seq = 0
        self.misses = 0
        self.ebytes = 0
        self.warmed = 0
        self.warm_path = String()
        self.tron = env_on("Q4X_EXPERTS")
        self.dov_d = List[Int](length=NE if LOGDE else 0, fill=0)
        self.dov_p = List[Int](length=NE if LOGDE else 0, fill=0)
        self.dov_s = List[Int](length=(NL * DOV_W + 4) if LOGDE else 0, fill=0)
        self.dov_v = False
        self.dov_live = False
        self.tr = open(getenv("Q4X_EXPERTS", "/dev/null") if self.tron else "/dev/null", "w")
        self.mtron = env_on("Q4X_MTP_TRACE")
        self.mtr = open(getenv("Q4X_MTP_TRACE", "/dev/null") if self.mtron else "/dev/null", "w")
        self.mtround = 0
        self.mstep = 0
        self.mverify = False
        self.hidpath = getenv("Q4X_HIDDEN", "")
        self.hidon = self.hidpath != "" and self.hidpath != "0"
        self.hidf32 = env_on("Q4X_HIDDEN_F32")
        self.hid = open(self.hidpath if self.hidon else "/dev/null", "w")
        self.hidn = 0
        self.hidtail = Int(getenv("Q4X_HIDDEN_TAIL", "0"))
        self.atton = env_on("Q4X_DUMP_ATT")
        self.att = open(getenv("Q4X_DUMP_ATT", "/dev/null") if self.atton else "/dev/null", "w")
        self.atttail = Int(getenv("Q4X_DUMP_TAIL", "12"))
        self.attn = 0
        self.keepon = env_on("Q4X_KEEP")
        self.kbias = self.ctx.enqueue_create_buffer[f32](NL * NE)
        self.kbias.enqueue_fill(0)
        if self.keepon:
            var kpath = getenv("Q4X_KEEP", "")
            var kh = self.ctx.enqueue_create_host_buffer[f32](NL * NE)
            self.ctx.synchronize()
            var kp = kh.unsafe_ptr()
            for i in range(NL * NE):
                kp[i] = Float32.MIN_FINITE
            var kcnt = List[Int](length=NL, fill=0)
            with open(kpath, "r") as f:
                for line in f.read().split("\n"):
                    var parts = String(line).split(" ")
                    if len(parts) < 2 or line.startswith("#"):
                        continue
                    var kl = atol(String(parts[0]))
                    var ke = atol(String(parts[1]))
                    if kl < 0 or kl >= NL or ke < 0 or ke >= NE:
                        raise Error("q4x: Q4X_KEEP line out of range: " + String(line))
                    if kp[kl * NE + ke] != 0:
                        kp[kl * NE + ke] = 0
                        kcnt[kl] += 1
            var ktot = 0
            for il in range(NL):
                if kcnt[il] < TOPK:
                    raise Error("q4x: Q4X_KEEP keeps " + String(kcnt[il]) + " experts in layer " + String(il) + ", need at least " + String(TOPK))
                ktot += kcnt[il]
            self.ctx.enqueue_copy(dst_buf=self.kbias, src_buf=kh)
            self.ctx.synchronize()
            _ = kh.unsafe_ptr()
            print("q4x: keep", ktot, "of", NL * NE, "routed experts from", kpath)
        elif env_on("Q4X_ABLATE"):
            self.keepon = True
            var apath = getenv("Q4X_ABLATE", "")
            var kh = self.ctx.enqueue_create_host_buffer[f32](NL * NE)
            self.ctx.synchronize()
            var kp = kh.unsafe_ptr()
            for i in range(NL * NE):
                kp[i] = 0
            var acnt = 0
            with open(apath, "r") as f:
                for line in f.read().split("\n"):
                    var parts = String(line).split(" ")
                    if len(parts) < 2 or line.startswith("#"):
                        continue
                    var al = atol(String(parts[0]))
                    var ae = atol(String(parts[1]))
                    if al < 0 or al >= NL or ae < 0 or ae >= NE:
                        raise Error("q4x: Q4X_ABLATE line out of range: " + String(line))
                    if kp[al * NE + ae] == 0:
                        kp[al * NE + ae] = Float32.MIN_FINITE
                        acnt += 1
            self.ctx.enqueue_copy(dst_buf=self.kbias, src_buf=kh)
            self.ctx.synchronize()
            _ = kh.unsafe_ptr()
            print("q4x: ablate", acnt, "of", NL * NE, "routed experts from", apath)
        self.hn = self.rw * PLE_HIST * HCD
        self.histd = self.ctx.enqueue_create_buffer[f32](self.hn)
        self.histd.enqueue_fill(0)
        var ngdn = NL + ((self.loop_depth - 1) * 16 if (self.loop_pass_banks and self.loop_depth > 1) else 0)
        self.cn = ngdn * self.rw * 3 * CONV_CH
        self.convd = self.ctx.enqueue_create_buffer[f32](self.cn)
        self.convd.enqueue_fill(0)
        self.sn_ = ngdn * self.rw * SV * SD * SD
        self.sd = self.ctx.enqueue_create_buffer[f32](self.sn_)
        self.sd.enqueue_fill(0)
        var natt = NATT + (1 if self.mtp else 0) + ((self.loop_depth - 1) * 4 if (self.loop_pass_banks and self.loop_depth > 1) else 0)
        # P1 KV-quant (gated): default f32. bf16 halves K+V (-5 GiB @256k).
        # kvq: 0=f32, 1=bf16 both, 2=kbf16 only, 3=vbf16 only (bisect modes).
        var k_f32 = natt * self.kvmax * NKV * HD if (self.kvq == 0 or self.kvq == 3) else 1
        var v_f32 = natt * self.kvmax * NKV * HD if (self.kvq == 0 or self.kvq == 2) else 1
        var k_bf16 = natt * self.kvmax * NKV * HD if (self.kvq == 1 or self.kvq == 2) else 1
        var v_bf16 = natt * self.kvmax * NKV * HD if (self.kvq == 1 or self.kvq == 3) else 1
        self.kcd = self.ctx.enqueue_create_buffer[f32](k_f32)
        self.vcd = self.ctx.enqueue_create_buffer[f32](v_f32)
        self.kcd16 = self.ctx.enqueue_create_buffer[bf16](k_bf16)
        self.vcd16 = self.ctx.enqueue_create_buffer[bf16](v_bf16)
        self.ikrd = self.ctx.enqueue_create_buffer[f32](NATT * self.kvmax * IDX_D)
        self.mgs = FF * (H // 32) * Q4_BYTES
        self.mds = H * (FF // 32) * Q4_BYTES
        self.mexp = self.ctx.enqueue_create_buffer[u8](3 * NE * self.mgs if self.mtp else 256)
        var dtap_rows = 8  # must match dflash SM
        self.dflash_taps = self.ctx.enqueue_create_buffer[f32](5 * dtap_rows * H if self.dflash_on else 64)
        self.dflash_tap_rows = dtap_rows
        var use_loop_bufs = self.loop_loaded and self.loop_mix_on and self.loop_depth > 1
        self.loop_anchor = self.ctx.enqueue_create_buffer[f32](self.cap * HCD if use_loop_bufs else 1)
        self.loop_sprev = self.ctx.enqueue_create_buffer[f32](self.cap * HCD if use_loop_bufs else 1)
        self.loop_cat = self.ctx.enqueue_create_buffer[f32](self.cap * 2 * HCD if use_loop_bufs else 1)
        self.loop_mid = self.ctx.enqueue_create_buffer[f32](self.cap * 128 if use_loop_bufs else 1)
        self.loop_delta = self.ctx.enqueue_create_buffer[f32](self.cap * HCD if use_loop_bufs else 1)
        self.loop_rms_a = self.ctx.enqueue_create_buffer[f32](self.cap * HC if use_loop_bufs else 1)
        self.loop_rms_ns = self.ctx.enqueue_create_buffer[f32](self.cap * HC if use_loop_bufs else 1)
        self.df = List[DFlash]()
        if self.dflash_on:
            if H != 2048 and H != 5120:
                raise Error("dflash: unsupported H=" + String(H))
            var emb_off = self.woff["token_embd.weight"]
            var eg = self.ix["token_embd.weight"].gtype
            var ek = 0 if eg == 8 else 1
            var head_off = self.woff["output.weight"]
            var hg = self.ix["output.weight"].gtype
            var hk = 1
            if hg == 12:
                hk = 12  # GT_Q4K
            elif hg == 14:
                hk = 14  # GT_Q6K
            elif hg == 8:
                hk = 0   # Q8_0
            self.df.append(DFlash(self.ctx, self.dflash_pack, self.wd.copy(), emb_off, head_off, hk, ek))
            print("q4x: dflash2 on pack", self.dflash_pack, "head_gtype", hg, "head_kind", hk, "emb_gtype", eg)
        self.ehth = self.ctx.enqueue_create_host_buffer[i32](4)
        self.mtab = self.ctx.enqueue_create_buffer[i64](3 * NE)
        var mc = self.mcap
        self.mtiles = self.ctx.enqueue_create_buffer[i32](4 * mc * TOPK)
        self.mxmap = self.ctx.enqueue_create_buffer[i32](mc * TOPK)
        self.mymap = self.ctx.enqueue_create_buffer[i32](mc * TOPK)
        self.xeh = self.ctx.enqueue_create_buffer[bf16](mc * HC * 2 * H)
        self.ehtd = self.ctx.enqueue_create_buffer[i32](4 * mc * mc * HC)
        self.ehth = self.ctx.enqueue_create_host_buffer[i32](4 * mc * mc * HC)
        self.ehoff = List[Int]()
        self.vtd = self.ctx.enqueue_create_buffer[i32](4 * mc + 4 * mc * mc)
        self.amp = self.ctx.enqueue_create_buffer[f32](mc * AM_NB * 3)
        self.v4off = List[Int]()
        self.vids = self.ctx.enqueue_create_buffer[i32](2 * mc)
        self.vprob = self.ctx.enqueue_create_buffer[f32](2 * mc)
        self.vidh = self.ctx.enqueue_create_host_buffer[i32](2 * mc)
        self.vprh = self.ctx.enqueue_create_host_buffer[f32](2 * mc)
        var vh = self.ctx.enqueue_create_host_buffer[i32](4 * mc + 4 * mc * mc)
        for i in range(mc):
            vh.unsafe_ptr()[4 * i] = 0
            vh.unsafe_ptr()[4 * i + 1] = Int32(i)
            vh.unsafe_ptr()[4 * i + 2] = 1
            vh.unsafe_ptr()[4 * i + 3] = 0
        var vo = 4 * mc
        for n in range(1, mc + 1):
            self.v4off.append(vo)
            for i in range((n + PF_R - 1) // PF_R):
                vh.unsafe_ptr()[vo] = 0
                vh.unsafe_ptr()[vo + 1] = Int32(i * PF_R)
                vh.unsafe_ptr()[vo + 2] = Int32(min(PF_R, n - i * PF_R))
                vh.unsafe_ptr()[vo + 3] = 0
                vo += 4
        self.ctx.enqueue_copy(dst_buf=self.vtd, src_buf=vh)
        var eo = 0
        var eth = self.ehth.unsafe_ptr()
        for n in range(1, mc + 1):
            self.ehoff.append(eo)
            var rows = n * HC
            for i in range((rows + PF_R - 1) // PF_R):
                eth[eo] = 0
                eth[eo + 1] = Int32(i * PF_R)
                eth[eo + 2] = Int32(min(PF_R, rows - i * PF_R))
                eth[eo + 3] = 0
                eo += 4
        self.ctx.enqueue_copy(dst_buf=self.ehtd, src_buf=self.ehth)
        self.ctx.synchronize()
        if self.mtp:
            var p = "blk." + String(MTP_L) + "."
            var addrs = List[Int]()
            var gtypes = List[Int]()
            for nm in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]:
                var r = self.ix[p + nm]
                if r.gtype != 8 and r.gtype != 12:
                    print("q4x: MTP disabled: " + p + nm + " ggml type " + String(r.gtype) + " (expected Q8_0 or Q4_K)")
                    self.mtp = False
                    self.spec = 0
                    break
                addrs.append(r.addr)
                gtypes.append(r.gtype)
            if self.mtp:
                Self.load_mtp(self.ctx, addrs, gtypes, self.mexp, self.mgs, self.mcap, self.mtiles, self.mxmap, self.mymap)
                print("q4x: MTP head output type", self.ix["output.weight"].gtype, "embd", self.ix["token_embd.weight"].gtype)
        self.ikh = self.ctx.enqueue_create_host_buffer[f32](self.kvmax * IDX_D)
        self.idxw = Int(getenv("Q4X_IDXW", String(IDX_W)))
        self.attsplit = Int(getenv("Q4X_ATTSPLIT", "512"))
        print("q4x: attsplit", self.attsplit)
        self.vish = self.ctx.enqueue_create_host_buffer[u8](self.kvmax)
        self.visd = self.ctx.enqueue_create_buffer[u8](self.kvmax)
        self.ctx.synchronize()
        var cache_bytes = Int(getenv("Q4X_ECACHE_GB", "0")) * (1 << 30)
        if cache_bytes == 0:
            cache_bytes = Self.vram_free() - Int(getenv("Q4X_ECACHE_MARGIN_MB", "2048")) * (1 << 20)
        var nslots = cache_bytes // self.slot
        if nslots < TOPK:
            raise Error("q4x: " + String(cache_bytes) + " bytes left for the expert cache, need " + String(TOPK * self.slot))
        print("q4x: expert cache", nslots, "slots of", self.slot, "bytes (", nslots * self.slot >> 20, "MB ); kv", self.kvmax, "; batch cap", cap)
        self.ec = self.ctx.enqueue_create_buffer[u8](nslots * self.slot)
        self.slot_of = Dict[Int, Int]()
        self.slot_key = List[Int](length=nslots, fill=-1)
        self.slot_ref = List[Bool](length=nslots, fill=False)
        self.slot_epoch = List[Int32](length=nslots, fill=-1)
        self.free_slots = List[Int]()
        for c in range(nslots):
            self.free_slots.append(nslots - 1 - c)
        self.hand = 0
        self.ikr = List[Vec]()
        self.ipool = List[Vec]()
        for _ in range(NATT):
            self.ikr.append(Vec())
            self.ipool.append(Vec())
        self.toks = List[Int]()
        self.vin = Vec()
        self.mem_ok = False
        self.mem_toks = List[Int]()
        self.mem_kv0 = 0
        self.mem_rc = 0
        self.snap_pos = List[Int]()
        self.snap_rc = List[Int]()
        self.snap_keep = List[Int]()
        self.snap_h = List[HostBuffer[f32]]()
        self.snap_c = List[HostBuffer[f32]]()
        self.snap_s = List[HostBuffer[f32]]()
        self.full_ngdn = ngdn
        self.full_slots = List[FullPromptSlot]()
        self.full_dirty = False
        self.full_mem_on = (getenv("Q4X_SLEEP_CKPT", "") != "" or env_on("Q4X_MEM_FULL")) and self.kvq == 0
        self.kv_stage = self.ctx.enqueue_create_host_buffer[f32](2048 * NKV * HD if self.full_mem_on else 1)
        self.full_stage_c = self.ctx.enqueue_create_host_buffer[f32](ngdn * self.rw * 3 * CONV_CH if self.full_mem_on else 1)
        self.full_stage_s = self.ctx.enqueue_create_host_buffer[f32](ngdn * self.rw * SV * SD * SD if self.full_mem_on else 1)
        self.full_stage_h = self.ctx.enqueue_create_host_buffer[f32](self.rw * PLE_HIST * HCD if self.full_mem_on else 1)
        self.dump = env_on("Q4X_DUMP")
        self.psync = env_on("Q4X_PROF")
        self.pending = False
        self.dc = Dict[String, Int]()
        self.dn = 0
        self.role = String()
        self.nofuse = env_on("Q4X_UNFUSED")
        self.pend_ffn = False
        self.prof = List[Int](length=8, fill=0)
        self.ctx.synchronize()
        self.xp = List[XPack]()
        self.ring = List[XRing]()
        self.pg = List[XPager]()
        self.rpa = 0
        self.pdone = -1
        self.victims = False
        self.pchk = env_on("Q4X_PACK_CHECK")
        self.prof_path = getenv("Q4X_PROFILE", "")
        self.pc = List[Int](length=8, fill=0)
        self.ple_pf = getenv("Q4X_PLE_PREFETCH", "1" if IS_35B else "") not in ["", "0"]
        if self.paged:
            var xp = XPack(ppath, True)
            if xp.nl != NL or xp.ne != NE:
                raise Error("q4x: " + ppath + " is not a pack of this model (layers, experts or record size differ)")
            for il in range(NL):
                var q = "blk." + String(il) + "."
                var rg = self.ix[q + "ffn_gate_exps.weight"]
                var ru = self.ix[q + "ffn_up_exps.weight"]
                var rd = self.ix[q + "ffn_down_exps.weight"]
                if xp.pb[3 * il] != ggml_row_bytes(rg.gtype, H) * FF or xp.pb[3 * il + 1] != ggml_row_bytes(ru.gtype, H) * FF or xp.pb[3 * il + 2] != ggml_row_bytes(rd.gtype, FF) * H or xp.pt[3 * il] != rg.gtype or xp.pt[3 * il + 1] != ru.gtype or xp.pt[3 * il + 2] != rd.gtype:
                    raise Error("q4x: layer " + String(il) + " of " + ppath + " differs from the GGUF expert tensors (sizes or ggml types)")
            var rslot = xp.max_stride
            var nr = max(64, Int(atof(getenv("Q4X_RAM_GB", "1")) * Float64(1 << 30)) // rslot)
            var excl = getenv("Q4X_RAM_EXCL", "0") == "1"
            self.rpa = xr_pages(nr * rslot)
            var tp = perf_counter_ns()
            var rrc = rt_lib().get_function[Int32](rt_name("hipHostRegister"))(self.rpa, nr * rslot, rt_host_register_flags(UInt32(0x02)))
            if rrc != 0:
                raise Error("q4x: hipHostRegister of the " + String(nr * rslot >> 20) + " MB RAM tier rc " + String(rrc))
            self.rp = HostBuffer[u8](self.ctx, MutPointer[Scalar[u8], MutUntrackedOrigin](unsafe_from_address=self.rpa), nr * rslot, owning=False)
            self.victims = excl and nr >= 1024
            self.pg.append(XPager(nslots, nr, NL * NE, self.victims))
            self.ring.append(XRing(64))
            print("q4x: paged vram_slots", nslots, "ram_slots", nr, "ram_mb", nr * rslot >> 20, "ram_tier", "exclusive" if self.victims else "inclusive", "pin_s", Float64(perf_counter_ns() - tp) / 1e9, "check", 1 if self.pchk else 0, "pack_gb", Float64(xp.file_bytes) / 1e9)
            self.xp.append(xp^)
            self.page_preload()
        else:
            self.rp = HostBuffer[u8](self.ctx, MutPointer[Scalar[u8], MutUntrackedOrigin](unsafe_from_address=Int(self.eh.unsafe_ptr())), 1, owning=False)
        var warm = getenv("Q4X_WARM", "")
        if warm == "" and exists(shard + ".warm"):
            warm = shard + ".warm"
        if warm != "" and warm != "0" and not self.paged:
            self.warm_path = warm
            var wpct = max(0, min(100, Int(getenv("Q4X_WARM_PCT", String(95 if IS_35B else WARM_PCT)))))
            var keep = max(len(self.slot_key) - len(self.slot_key) * wpct // 100, 0)
            with open(warm, "r") as f:
                for line in f.read().split("\n"):
                    if len(self.free_slots) <= keep:
                        break
                    var parts = String(line).split(" ")
                    if len(parts) < 2 or line.startswith("#"):
                        continue
                    var il = atol(String(parts[0]))
                    var id = atol(String(parts[1]))
                    if id < 0 or id >= NE or il < 0 or il > (MTP_L if IS_35B else NL - 1):
                        raise Error("q4x: warm expert out of range: " + String(line))
                    if IS_35B and il == MTP_L:
                        continue
                    if il * NE + id in self.slot_of:
                        continue
                    _ = self.fetch(il, id)
                    self.warmed += 1
                    if self.warmed % TOPK == 0:
                        self.ctx.synchronize()
            self.ctx.synchronize()
            self.misses = 0
            self.ebytes = 0
            print("q4x: warmed", self.warmed, "experts from", warm, "(", len(self.free_slots), "slots left free )")
            self.ctx.enqueue_copy(dst_buf=self.slot_table_d, src_buf=self.slot_table_h)

    @staticmethod
    def q8_to_q4(src: Int, dst: Int, nblk: Int):
        var s = BPtr(unsafe_from_address=src)
        var d = BPtr(unsafe_from_address=dst)
        for b in range(nblk):
            var so = b * Q8_BYTES
            var do = b * Q4_BYTES
            var d8 = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](UInt16(s[so]) | (UInt16(s[so + 1]) << 8))).cast[f32]()[0]
            var amax = Float32(0)
            var mx = Float32(0)
            for j in range(32):
                var v = d8 * Float32(bitcast[DType.int8, 1](SIMD[u8, 1](s[so + 2 + j]))[0])
                if abs(v) > amax:
                    amax = abs(v)
                    mx = v
            var dd = mx / -8
            var idd = Float32(1) / dd if dd != 0 else Float32(0)
            var h = bitcast[DType.uint16, 1](SIMD[DType.float16, 1](dd.cast[DType.float16]()))[0]
            d[do] = (h & 0xFF).cast[u8]()
            d[do + 1] = (h >> 8).cast[u8]()
            for j in range(16):
                var x0 = d8 * Float32(bitcast[DType.int8, 1](SIMD[u8, 1](s[so + 2 + j]))[0]) * idd
                var x1 = d8 * Float32(bitcast[DType.int8, 1](SIMD[u8, 1](s[so + 2 + j + 16]))[0]) * idd
                var q0 = min(15, Int(x0 + 8.5))
                var q1 = min(15, Int(x1 + 8.5))
                d[do + 2 + j] = UInt8(q0 | (q1 << 4))

    @staticmethod
    def q4k_to_q4(src: Int, dst: Int, nsb: Int):
        var s = BPtr(unsafe_from_address=src)
        var d = BPtr(unsafe_from_address=dst)
        for b in range(nsb):
            var so = b * Q4K_BYTES
            var dsc = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](UInt16(s[so]) | (UInt16(s[so + 1]) << 8))).cast[f32]()[0]
            var dmn = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](UInt16(s[so + 2]) | (UInt16(s[so + 3]) << 8))).cast[f32]()[0]
            for sub in range(8):
                var sc: Int
                var mn: Int
                if sub < 4:
                    sc = Int(s[so + 4 + sub]) & 63
                    mn = Int(s[so + 8 + sub]) & 63
                else:
                    sc = (Int(s[so + 8 + sub]) & 15) | ((Int(s[so + sub]) >> 6) << 4)
                    mn = (Int(s[so + 8 + sub]) >> 4) | ((Int(s[so + 4 + sub]) >> 6) << 4)
                var fa = dsc * Float32(sc)
                var fm = dmn * Float32(mn)
                var qo = so + 16 + (sub // 2) * 32
                var hi = sub % 2
                var amax = Float32(0)
                var mx = Float32(0)
                for l in range(32):
                    var qb = Int(s[qo + l])
                    var nib = (qb >> 4) if hi == 1 else (qb & 15)
                    var v = fa * Float32(nib) - fm
                    if abs(v) > amax:
                        amax = abs(v)
                        mx = v
                var dd = mx / -8
                var idd = Float32(1) / dd if dd != 0 else Float32(0)
                var h = bitcast[DType.uint16, 1](SIMD[DType.float16, 1](dd.cast[DType.float16]()))[0]
                var do = (b * 8 + sub) * Q4_BYTES
                d[do] = (h & 0xFF).cast[u8]()
                d[do + 1] = (h >> 8).cast[u8]()
                for l in range(16):
                    var b0 = Int(s[qo + l])
                    var b1 = Int(s[qo + l + 16])
                    var n0 = (b0 >> 4) if hi == 1 else (b0 & 15)
                    var n1 = (b1 >> 4) if hi == 1 else (b1 & 15)
                    var x0 = (fa * Float32(n0) - fm) * idd
                    var x1 = (fa * Float32(n1) - fm) * idd
                    var q0 = min(15, Int(x0 + 8.5))
                    var q1 = min(15, Int(x1 + 8.5))
                    d[do + 2 + l] = UInt8(q0 | (q1 << 4))

    @staticmethod
    def load_mtp(ctx: DeviceContext, addrs: List[Int], gtypes: List[Int], mexp: DeviceBuffer[u8], mgs: Int, mcap: Int, mtiles: DeviceBuffer[i32], mxmap: DeviceBuffer[i32], mymap: DeviceBuffer[i32]) raises:
        var t0 = perf_counter_ns()
        var nb = mgs // Q4_BYTES
        var nsb = nb // 8
        var hst = ctx.enqueue_create_host_buffer[u8](3 * NE * mgs)
        var hp = Int(hst.unsafe_ptr())
        for k in range(3):
            var src = addrs[k]
            var dst = hp + k * NE * mgs
            var gt = gtypes[k]
            if gt == 12 and nb % 8 != 0:
                raise Error("q4x: MTP Q4_K experts need a multiple of 8 Q4_0 blocks per expert")
            def part(e: Int) {imm src, imm dst, imm nb, imm gt, imm nsb}:
                if gt == 12:
                    Q4X.q4k_to_q4(src + e * nsb * Q4K_BYTES, dst + e * nb * Q4_BYTES, nsb)
                else:
                    Q4X.q8_to_q4(src + e * nb * Q8_BYTES, dst + e * nb * Q4_BYTES, nb)
            parallelize(part, NE, 16)
        ctx.enqueue_copy(dst_buf=mexp, src_buf=hst)
        var th = ctx.enqueue_create_host_buffer[i32](4 * mcap * TOPK)
        var xh = ctx.enqueue_create_host_buffer[i32](mcap * TOPK)
        var yh = ctx.enqueue_create_host_buffer[i32](mcap * TOPK)
        for g in range(mcap * TOPK):
            th.unsafe_ptr()[4 * g] = Int32(g)
            th.unsafe_ptr()[4 * g + 1] = Int32(g)
            th.unsafe_ptr()[4 * g + 2] = 1
            th.unsafe_ptr()[4 * g + 3] = 0
            xh.unsafe_ptr()[g] = Int32(g // TOPK)
            yh.unsafe_ptr()[g] = Int32(g)
        ctx.enqueue_copy(dst_buf=mtiles, src_buf=th)
        ctx.enqueue_copy(dst_buf=mxmap, src_buf=xh)
        ctx.enqueue_copy(dst_buf=mymap, src_buf=yh)
        ctx.synchronize()
        print("q4x: MTP experts Q8_0/Q4_K -> Q4_0", 3 * NE * mgs >> 20, "MB resident, s", Float64(perf_counter_ns() - t0) / 1e9)

    @staticmethod
    def hip_coherent(nbytes: Int) raises -> Int:
        var lib = rt_lib()
        var addr = Int(0)
        var rc = lib.get_function[Int32](rt_name("hipHostMalloc"))(MutPointer(to=addr), nbytes, rt_host_alloc_flags(UInt32(0x40000002)))
        if rc != 0 or addr == 0:
            raise Error("q4x: hipHostMalloc(coherent) rc " + String(rc))
        var z = BPtr(unsafe_from_address=addr)
        for i in range(nbytes):
            z[unsafe_offset=i] = 0
        return addr

    @staticmethod
    def vram_free() raises -> Int:
        var best = 0
        var free = 0
        for card in range(4):
            var d = "/sys/class/drm/card" + String(card) + "/device/"
            try:
                var total = atol(String(open(d + "mem_info_vram_total", "r").read()).strip())
                var used = atol(String(open(d + "mem_info_vram_used", "r").read()).strip())
                if total > best:
                    best = total
                    free = total - used
            except:
                pass
        if best == 0:
            raise Error("q4x: no amdgpu VRAM counters under /sys/class/drm; set Q4X_ECACHE_GB")
        return free

    def victim(mut self) raises -> Int:
        if len(self.free_slots) > 0:
            return self.free_slots.pop()
        var n = len(self.slot_key)
        while self.slot_ref[self.hand] or self.slot_epoch[self.hand] == self.seq:
            if self.slot_epoch[self.hand] != self.seq:
                self.slot_ref[self.hand] = False
            self.hand = (self.hand + 1) % n
        var sl = self.hand
        self.hand = (self.hand + 1) % n
        var old_key = self.slot_key[sl]
        _ = self.slot_of.pop(old_key)
        self.slot_table_h[old_key] = Int32(-1)
        self.ctx.enqueue_copy(dst_buf=self.slot_table_d.create_sub_buffer[i32](old_key, 1), src_buf=self.slot_table_h.create_sub_buffer[i32](old_key, 1))
        return sl

    @staticmethod
    def dev_f32(name: String) -> Bool:
        return name.endswith("ple_conv1d.weight")

    @staticmethod
    def dense_gpu(name: String, r: TensorRef) -> Bool:
        if r.gtype == 0 or r.gtype == 1 or name.endswith("_exps.weight") or name == "per_layer_token_embd.weight":
            return False
        return r.gtype != 30 or not Q4X.dev_f32(name)

    @staticmethod
    def recr(il: Int) -> Bool:
        return (il + 1) % 4 != 0

    def d(self, name: String, il: Int, x: Vec):
        if self.dump:
            print("D", name, il, vsum(x))

    def dd(self, name: String, il: Int, buf: DeviceBuffer[f32], off: Int, n: Int, st: Int) raises:
        if self.dump:
            for t in range(self.T):
                var y = self.dl(buf, off + t * st, n)
                var s = Float64(0)
                for i in range(n):
                    s += Float64(y[i])
                print("D", name, il, t, s)

    def dl(self, buf: DeviceBuffer[f32], off: Int, n: Int) raises -> FPtr:
        self.ctx.enqueue_copy(dst_buf=self.yh.create_sub_buffer[f32](0, n), src_buf=buf.create_sub_buffer[f32](off, n))
        self.ctx.synchronize()
        return FPtr(unsafe_from_address=Int(self.yh.unsafe_ptr()))

    def fp(self, name: String) raises -> FPtr:
        if name in self.foff:
            return FPtr(unsafe_from_address=Int(self.fd.unsafe_ptr()) + 4 * self.foff[name])
        raise Error("q4x: " + name + " is not on the device as f32")

    def f32p(self, name: String) raises -> FPtr:
        var r = self.ix[name]
        if r.gtype == 0:
            return FPtr(unsafe_from_address=r.addr)
        raise Error("q4x: " + name + " is not F32")

    @staticmethod
    def da(buf: DeviceBuffer[f32], off: Int) -> FPtr:
        return FPtr(unsafe_from_address=Int(buf.unsafe_ptr()) + 4 * off)

    @staticmethod
    def ia(buf: DeviceBuffer[i32]) -> IPtr:
        return IPtr(unsafe_from_address=Int(buf.unsafe_ptr()))

    @staticmethod
    def ha(buf: DeviceBuffer[bf16]) -> HPtr:
        return HPtr(unsafe_from_address=Int(buf.unsafe_ptr()))

    @always_inline
    def cnt(mut self, kind: String):
        comptime if COUNT_DISPATCH:
            if self.T == 1:
                self.dc[kind] = self.dc.get(kind, 0) + 1

    @always_inline
    def rl(mut self, role: String):
        comptime if COUNT_DISPATCH:
            self.role = role

    def tc(self) -> Int:
        return (self.T + PF_R - 1) // PF_R if self.T > 1 else 1

    def go[GT: Int, R: Int, KQ2: Bool, DENSE: Bool, L32: Bool, XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], wa: Int, tab: Int, tiles: Int, nt: Int, xmap: Int, ymap: Int, ya: Int, yst: Int, k: Int, n: Int, nsub: Int, rowb: Int, L: Int, act: Int, xq: Int, xqst: Int, scale: Float32) raises:
        comptime K = amar_q4x_gemm[GT, R, KQ2, XL, DENSE, L32]
        var pw = 2 if KQ2 else (1 if L32 else 32 // L)
        var flags = (1 if xmap != 0 else 0) | (2 if ymap != 0 else 0)
        self.cnt("gemm " + self.role)
        self.ctx.enqueue_function[K](X, BPtr(unsafe_from_address=wa), LPtr(unsafe_from_address=tab), IPtr(unsafe_from_address=tiles), IPtr(unsafe_from_address=xmap if xmap != 0 else tiles), IPtr(unsafe_from_address=ymap if ymap != 0 else tiles), FPtr(unsafe_from_address=ya), HPtr(unsafe_from_address=xq if xq != 0 else ya), Int32(k), Int32(n), Int32(nsub), Int32(rowb), Int32(L), Int32(yst), Int32(xqst), Int32(act), scale, Int32(flags), grid_dim=((n + 8 * pw - 1) // (8 * pw), nt), block_dim=256)

    @staticmethod
    def q2_lanes(k: Int) -> Int:
        var nb = k // 64
        var L = 32
        while L > 1 and nb % L != 0:
            L //= 2
        return L

    def launch[R: Int, XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], gt: Int, wa: Int, tab: Int, tiles: Int, nt: Int, xmap: Int, ymap: Int, ya: Int, yst: Int, k: Int, n: Int, nsub: Int, rowb: Int, act: Int = 0, xq: Int = 0, xqst: Int = 0, scale: Float32 = 0) raises:
        var dense = tab == Int(self.ztab.unsafe_ptr()) and n == nsub and xmap == 0 and ymap == 0
        var L = Self.q2_lanes(k) if gt == 42 else 32
        if gt == 11 and dense:
            self.go[11, R, True, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 11:
            self.go[11, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 23 and dense:
            self.go[23, R, True, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 23:
            self.go[23, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 12 and dense:
            self.go[12, R, True, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 12 and IS_35B:
            self.go[12, R, True, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 14 and dense:
            self.go[14, R, True, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 14 and IS_35B:
            self.go[14, R, True, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 13 and dense:
            self.go[13, R, True, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 13:
            self.go[13, R, True, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 42 and dense and L == 32:
            self.go[42, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 42:
            self.go[42, R, False, False, False](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 30 and dense:
            self.go[30, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 30:
            self.go[30, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 20 and dense:
            self.go[20, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 20:
            self.go[20, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 8 and dense:
            self.go[8, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 8:
            self.go[8, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 2 and dense:
            self.go[2, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 2:
            self.go[2, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 6 and dense:
            self.go[6, R, False, True, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 6:
            self.go[6, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 16:
            self.go[16, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 29:
            self.go[29, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 17:
            self.go[17, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 18:
            self.go[18, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 21:
            self.go[21, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        elif gt == 22:
            self.go[22, R, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
        else:
            comptime if R == 1:
                if gt == 12:
                    self.go[12, 1, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
                    return
                elif gt == 14:
                    self.go[14, 1, False, False, True](X, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, L, act, xq, xqst, scale)
                    return
            raise Error("q4x: no GEMM for ggml type " + String(gt) + " at R " + String(R))

    def gemm[XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], gt: Int, wa: Int, tab: Int, tiles: Int, nt: Int, xmap: Int, ymap: Int, ya: Int, yst: Int, k: Int, n: Int, nsub: Int, rowb: Int, act: Int = 0, xq: Int = 0, xqst: Int = 0, scale: Float32 = 0) raises:
        if self.T == 1:
            self.launch[1](X, gt, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, act, xq, xqst, scale)
        elif IS_35B and self.T == 2:
            self.launch[2](X, gt, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, act, xq, xqst, scale)
        elif IS_35B and self.T == 3:
            self.launch[3](X, gt, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, act, xq, xqst, scale)
        else:
            self.launch[PF_R](X, gt, wa, tab, tiles, nt, xmap, ymap, ya, yst, k, n, nsub, rowb, act, xq, xqst, scale)

    def gemv[XL: TensorLayout](mut self, name: String, X: TileTensor[bf16, XL, MutAnyOrigin], y: FPtr, yst: Int, act: Int = 0, xq: Int = 0, xqst: Int = 0, scale: Float32 = 0) raises -> Int:
        var r = self.ix[name]
        var k = r.dims[0]
        var n = r.dims[1]
        if name in self.fskip:
            return n
        comptime if COUNT_DISPATCH:
            self.role = String(name[byte=(_pos(name.find(".", 4)) + 1 if name.startswith("blk.") else 0):])
        n = self.frows.get(name, n)
        self.gemm(X, r.gtype, Int(self.wd.unsafe_ptr()) + self.woff[name], Int(self.ztab.unsafe_ptr()), Int(self.dtd.unsafe_ptr()), self.ndt, 0, 0, Int(y), yst, k, n, n, ggml_row_bytes(r.gtype, k), act, xq, xqst, scale)
        return n

    def fmv(mut self, name: String, x: FPtr, xst: Int, y: FPtr, yst: Int, name2: String = "") raises:
        var r = self.ix[name]
        var k = r.dims[0]
        var n = r.dims[1] if len(r.dims) > 1 else 1
        if r.gtype == 0:
            # F32 rows as stored (UD-IQ1_M: router, inject, SSM alpha/beta); the BF16 kernel below is unchanged
            var f = self.fp(name)
            var f2 = f
            var m1 = n
            if name2 != "":
                var q2 = self.ix[name2]
                if q2.gtype != 0:
                    raise Error("q4x: " + name + " is F32 but " + name2 + " is not")
                f2 = self.fp(name2)
                n += q2.dims[1] if len(q2.dims) > 1 else 1
            self.cnt("fmv n" + String(n))
            if self.T == 1:
                self.ctx.enqueue_function[amar_q4x_fmv32[1]](f, f2, Int32(m1), x, Int32(xst), y, Int32(yst), Int32(k), Int32(n), Int32(self.T), grid_dim=((n + 7) // 8, 1), block_dim=256)
            else:
                self.ctx.enqueue_function[amar_q4x_fmv32[PF_R]](f, f2, Int32(m1), x, Int32(xst), y, Int32(yst), Int32(k), Int32(n), Int32(self.T), grid_dim=((n + 7) // 8, self.tc()), block_dim=256)
            return
        if r.gtype != 30:
            raise Error("q4x: " + name + " is neither BF16 nor F32")
        var w = WPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[name])
        var w2 = w
        var n1 = n
        if name2 != "":
            w2 = WPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[name2])
            var r2 = self.ix[name2]
            n += r2.dims[1] if len(r2.dims) > 1 else 1
        self.cnt("fmv n" + String(n))
        if self.T == 1:
            self.ctx.enqueue_function[amar_q4x_fmv[1]](w, w2, Int32(n1), x, Int32(xst), y, Int32(yst), Int32(k), Int32(n), Int32(self.T), grid_dim=((n + 7) // 8, 1), block_dim=256)
        else:
            self.ctx.enqueue_function[amar_q4x_fmv[PF_R]](w, w2, Int32(n1), x, Int32(xst), y, Int32(yst), Int32(k), Int32(n), Int32(self.T), grid_dim=((n + 7) // 8, self.tc()), block_dim=256)

    def embed_rows(mut self, idp: IPtr) raises:
        var r = self.ix["token_embd.weight"]
        var rb = ggml_row_bytes(r.gtype, H)
        var ew = BPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff["token_embd.weight"])
        var ey = Self.da(self.yb, 0)
        if r.gtype == 11:
            self.cnt("q3k_row")
            self.ctx.enqueue_function[amar_q4x_q3k_row](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H // 256 * 8 + 63) // 64, self.T), block_dim=64)
        elif r.gtype == 12:
            self.cnt("q4k_row")
            self.ctx.enqueue_function[amar_q4x_q4k_row](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=(H // 256, self.T), block_dim=256)
        elif r.gtype == 8:
            self.cnt("q80_row")
            self.ctx.enqueue_function[amar_q4x_q80_row](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H // 16 + 63) // 64, self.T), block_dim=64)
        elif r.gtype == 30:
            self.cnt("bf16_row")
            self.ctx.enqueue_function[amar_q4x_bf16_row](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H + 255) // 256, self.T), block_dim=256)
        elif r.gtype == 17:
            self.cnt("iq2xs_row")
            self.ctx.enqueue_function[amar_q4x_iq_row[17]](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H + 255) // 256, self.T), block_dim=256)
        elif r.gtype == 18:
            self.cnt("iq3xxs_row")
            self.ctx.enqueue_function[amar_q4x_iq_row[18]](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H + 255) // 256, self.T), block_dim=256)
        elif r.gtype == 21:
            self.cnt("iq3s_row")
            self.ctx.enqueue_function[amar_q4x_iq_row[21]](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H + 255) // 256, self.T), block_dim=256)
        elif r.gtype == 22:
            self.cnt("iq2s_row")
            self.ctx.enqueue_function[amar_q4x_iq_row[22]](ew, ey, Int32(YW), idp, Int32(rb), Int32(H), grid_dim=((H + 255) // 256, self.T), block_dim=256)
        else:
            raise Error("q4x: token_embd type " + String(r.gtype))

    def embed(mut self) raises:
        var ey = Self.da(self.yb, 0)
        if len(self.vin) == H:
            var hp = self.hh.unsafe_ptr()
            for i in range(H):
                hp[i] = self.vin[i]
            self.ctx.enqueue_copy(dst_buf=self.yb.create_sub_buffer[f32](0, H), src_buf=self.hh.create_sub_buffer[f32](0, H))
        else:
            self.embed_rows(Self.ia(self.idsd))
        self.dd("model.input_embed", -1, self.yb, 0, H, YW)
        self.cnt("bcast")
        self.ctx.enqueue_function[amar_q4x_bcast](ey, Int32(YW), Self.da(self.rb, 0), Int32(HCD), grid_dim=(HCD // 256, self.T), block_dim=256)

    def gnorm(mut self, x: FPtr, xst: Int, wname: String, o: FPtr, add: Int) raises:
        self.cnt("gnorm")
        self.ctx.enqueue_function[amar_q4x_gnorm](x, Int32(xst), self.fp(wname), o, Int32(HCD), Self.ha(self.xxn), Int32(HCD), Self.da(self.curb, 0), Int32(H), Self.da(self.injb, 0), Int32(HC), Int32(add), grid_dim=(HC, self.T), block_dim=256)

    def gnorm_res(mut self, wname: String, o: FPtr) raises:
        if self.pend_ffn:
            self.cnt("gnorm")
            self.ctx.enqueue_function[amar_q4x_gnorm_ffn](Self.da(self.rb, 0), Int32(HCD), self.fp(wname), o, Int32(HCD), Self.ha(self.xxn), Int32(HCD), Self.da(self.ydn, 0), Self.da(self.wtsb, 0), Self.da(self.yb, Y_SD), Int32(YW), Self.da(self.yb, NE), Int32(YW), Int32(TOPK), Self.da(self.injb, 0), Int32(HC), grid_dim=(HC, self.T), block_dim=256)
        else:
            self.gnorm(Self.da(self.rb, 0), HCD, wname, o, 1 if self.pending else 0)
        self.pending = False
        self.pend_ffn = False

    def ffn_sum(mut self) raises:
        self.cnt("ffn_out")
        self.ctx.enqueue_function[amar_q4x_ffn_out](Self.da(self.ydn, 0), Self.da(self.wtsb, 0), Self.da(self.yb, Y_SD), Int32(YW), Self.da(self.yb, NE), Int32(YW), Self.da(self.curb, 0), Int32(TOPK), grid_dim=(H // 256, self.T), block_dim=256)

    def hc_down[XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], dn: String, inj: String) raises:
        var r = self.ix[dn]
        var ni = self.ix[inj].dims[1]
        self.cnt("hcdown")
        self.ctx.enqueue_function[amar_q4x_hcdown[XL]](X, BPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[dn]), Int32(ggml_row_bytes(30, r.dims[0])), Int32(r.dims[0]), Int32(r.dims[1]), Self.da(self.yb, 0), Self.ha(self.xlo), Float32(1.0 / HC), WPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[inj]), Self.da(self.xnb, 0), Self.da(self.injb, 0), Int32(ni), grid_dim=(r.dims[1] // 8 + (ni + 7) // 8, 1), block_dim=256)

    def hc_up[XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], up: String) raises:
        var r = self.ix[up]
        self.cnt("hcup")
        self.ctx.enqueue_function[amar_q4x_hcup[XL]](X, BPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[up]), Int32(ggml_row_bytes(30, r.dims[0])), Int32(r.dims[0]), Self.da(self.xnb, 0), Self.da(self.curb, 0), Self.ha(self.xcur), grid_dim=(H // 8, 1), block_dim=256)

    def hc_down_q80[XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], dn: String) raises:
        var r = self.ix[dn]
        self.cnt("hcdown")
        self.ctx.enqueue_function[amar_q4x_hcdown_q80[XL]](X, BPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[dn]), Int32(ggml_row_bytes(8, r.dims[0])), Self.ha(self.xlo), Self.da(self.injb, 0), grid_dim=((r.dims[1] + 1) // 2, self.T), block_dim=64)

    def hc_up_q80[XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], up: String) raises:
        var r = self.ix[up]
        self.cnt("hcup")
        self.ctx.enqueue_function[amar_q4x_hcup_q80[XL]](X, BPtr(unsafe_from_address=Int(self.wd.unsafe_ptr()) + self.woff[up]), Int32(ggml_row_bytes(8, r.dims[0])), Int32(r.dims[0]), Self.da(self.xnb, 0), Self.da(self.curb, 0), Self.ha(self.xcur), grid_dim=(H // 16, self.T), block_dim=256)

    def shexp_gu_q80[R: Int, XL: TensorLayout](mut self, X: TileTensor[bf16, XL, MutAnyOrigin], gn: String, un: String) raises:
        var r = self.ix[gn]
        self.cnt("shexp_gu")
        var wb = Int(self.wd.unsafe_ptr())
        self.ctx.enqueue_function[amar_q4x_shexp_gu_q80[R, XL]](
            X, BPtr(unsafe_from_address=wb + self.woff[gn]), BPtr(unsafe_from_address=wb + self.woff[un]),
            Int32(ggml_row_bytes(8, r.dims[0])), Int32(r.dims[0]), Int32(r.dims[1]),
            Self.da(self.yb, 0), Int32(YW), Int32(Y_SG), Int32(Y_SU),
            grid_dim=((r.dims[1] + 3) // 4, 1), block_dim=128,
        )

    def hc_mix(mut self, pre: String, il: Int) raises:
        var y = Self.da(self.yb, 0)
        self.gnorm_res(pre + "norm.weight", Self.da(self.xnb, 0))
        var fuse = self.T == 1 and not self.nofuse and (pre + "down.weight") in self.ix.t and self.ix[pre + "down.weight"].gtype == 30 and self.ix[pre + "up.weight"].gtype == 30
        var Xn = TileTensor(self.xxn, row_major(self.cap, Idx[HCD]))
        var inj = pre + "inject.weight"
        if fuse and inj in self.ix.t and self.ix[inj].gtype == 30 and self.ix[pre + "down.weight"].dims[1] % 8 == 0:
            self.hc_down(Xn, pre + "down.weight", inj)
        elif (pre + "down_inject.weight") in self.ix.t:
            var di = pre + "down_inject.weight"
            if not self.nofuse and self.ix[di].gtype == 8 and self.ix[di].dims[0] == 8192 and self.ix[di].dims[1] == 260:
                self.hc_down_q80(Xn, di)
            else:
                _ = self.gemv(di, Xn, y, YW)
                self.ctx.enqueue_function[amar_q4x_hcdown_split](y, Int32(YW), Self.ha(self.xlo), Self.da(self.injb, 0), grid_dim=self.T, block_dim=256)
        else:
            _ = self.gemv(pre + "down.weight", Xn, y, YW, 1, Int(self.xlo.unsafe_ptr()), H, Float32(1.0 / HC))
            if inj in self.ix.t:
                if self.ix[inj].gtype == 30 or self.ix[inj].gtype == 0:
                    self.fmv(inj, Self.da(self.xnb, 0), HCD, Self.da(self.injb, 0), HC)
                else:
                    _ = self.gemv(inj, Xn, Self.da(self.injb, 0), HC)
        var Xl = TileTensor(self.xlo, row_major(self.cap, Idx[H]))
        if fuse:
            self.hc_up(Xl, pre + "up.weight")
        elif not self.nofuse and self.ix[pre + "up.weight"].gtype == 8 and self.ix[pre + "up.weight"].dims[0] == 256:
            self.hc_up_q80(Xl, pre + "up.weight")
        else:
            _ = self.gemv(pre + "up.weight", Xl, y, YW)
            self.cnt("hcmix")
            self.ctx.enqueue_function[amar_q4x_hcmix](Self.da(self.xnb, 0), Int32(HCD), y, Int32(YW), Self.da(self.curb, 0), Int32(H), Self.ha(self.xcur), Int32(H), grid_dim=(H // 256, self.T), block_dim=256)
        self.dd("hc_mixed", il, self.curb, 0, H, H)

    def combine(mut self):
        self.pending = True

    def ssm_layer(mut self, il: Int) raises:
        var p = "blk." + String(il) + "."
        var y = Self.da(self.yb, 0)
        var cur = Self.da(self.curb, 0)
        var Xc = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        if (p + "attn_qkv_gate.weight") in self.ix.t:
            _ = self.gemv(p + "attn_qkv_gate.weight", Xc, y, YW)
        else:
            _ = self.gemv(p + "attn_qkv.weight", Xc, y, YW)
            _ = self.gemv(p + "attn_gate.weight", Xc, Self.da(self.yb, Y_Z), YW)
        if (p + "ssm_beta_alpha.weight") in self.ix.t:
            _ = self.gemv(p + "ssm_beta_alpha.weight", Xc, Self.da(self.yb, Y_BETA), YW)
        else:
            self.fmv(p + "ssm_beta.weight", cur, H, Self.da(self.yb, Y_BETA), YW, p + "ssm_alpha.weight")
        var gi = il if (not self.loop_pass_banks or self.cur_pass == 0) else (NL + (self.cur_pass - 1) * 16 + (il - 12))
        var cst = Self.da(self.convd, gi * self.rw * 3 * CONV_CH) if self.S == 1 else Self.da(self.convs, 0)
        var sst = Self.da(self.sd, gi * self.rw * SV * SD * SD) if self.S == 1 else Self.da(self.sds, 0)
        var rc = Int32(self.rc) if self.S == 1 else Int32(0)
        var rw = Int32(self.rw) if self.S == 1 else Int32(1)
        if self.S > 1:
            self.convs.enqueue_fill(0)
            self.sds.enqueue_fill(0)
        var seqs = Self.ia(self.seqsd)
        self.cnt("ssm_conv")
        self.ctx.enqueue_function[amar_q4x_ssm_conv](y, Int32(YW), cst, self.fp(p + "ssm_conv1d.weight"), Self.da(self.iob, 0), Int32(IO_N), Self.da(self.yb, Y_ALPHA), Self.da(self.yb, Y_BETA), self.fp(p + "ssm_dt.bias"), self.fp(p + "ssm_a"), seqs, rc, rw, grid_dim=(CONV_CH // SD + 1, self.S), block_dim=SD)
        self.cnt("delta")
        self.ctx.enqueue_function[amar_q4x_delta](sst, Self.da(self.iob, 0), Int32(IO_N), 1 / sqrt(Float32(SD)), Self.da(self.yb, Y_Z), Int32(YW), self.fp(p + "ssm_norm.weight"), Self.ha(self.xo), Int32(OD), seqs, rc, rw, grid_dim=(SV, self.S), block_dim=4 * SD)
        self.dd("final_output", il, self.iob, 8256 if IS_35B else 10336, SV * SD, IO_N)
        _ = self.gemv(p + "ssm_out.weight", TileTensor(self.xo, row_major(self.cap, Idx[OD])), cur, H)
        self.dd("linear_attn_out", il, self.curb, 0, H, H)

    @staticmethod
    def rope(mut x: Vec, off: Int, pos: Int):
        var ts = Float32(ROPE_BASE) ** (Float32(-2.0) / NROT)
        var theta = Float32(pos)
        for i in range(NROT // 2):
            var c = cos(theta)
            var s = sin(theta)
            var x0 = x[off + i]
            var x1 = x[off + i + NROT // 2]
            x[off + i] = x0 * c - x1 * s
            x[off + i + NROT // 2] = x0 * s + x1 * c
            theta *= ts

    def indexer_vis(mut self, il: Int, ai: Int, pos: Int) raises -> Int:
        var p = "blk." + String(il) + "."
        var T = pos + 1
        if not env_on("Q4X_SPARSE") or env_on("Q4X_DENSE"):
            return 0
        if self.vis_on:
            return 0
        self.fmv(p + "indexer.k_proj.weight", Self.da(self.curb, 0), H, Self.da(self.ikrd, (ai * self.kvmax + pos) * IDX_D), IDX_D)
        if T <= self.idxw:
            return 0
        var have = len(self.ikr[ai]) // IDX_D
        self.ctx.enqueue_copy(dst_buf=self.ikh.create_sub_buffer[f32](0, (T - have) * IDX_D), src_buf=self.ikrd.create_sub_buffer[f32]((ai * self.kvmax + have) * IDX_D, (T - have) * IDX_D))
        self.ctx.synchronize()
        var kr = self.ikh.unsafe_ptr()
        for i in range((T - have) * IDX_D):
            self.ikr[ai].append(kr[i])
        var kn = self.f32p(p + "indexer.k_norm.weight")
        while len(self.ipool[ai]) // IDX_D < T // IDX_R:
            var b = len(self.ipool[ai]) // IDX_D
            var pl = zeros(IDX_D)
            for i in range(IDX_D):
                var acc = self.ikr[ai][(b * IDX_R) * IDX_D + i]
                for m in range(1, IDX_R):
                    acc = acc + self.ikr[ai][(b * IDX_R + m) * IDX_D + i]
                pl[i] = acc * (1.0 / IDX_R)
            var rs = rms_scale(pl, 0, IDX_D)
            for i in range(IDX_D):
                pl[i] = pl[i] * rs * kn[i]
            Self.rope(pl, 0, b * IDX_R)
            for v in pl:
                self.ipool[ai].append(v)
        self.fmv(p + "indexer.q_proj.weight", Self.da(self.curb, 0), H, Self.da(self.yb, Y_IDX), YW)
        var qy = self.dl(self.yb, Y_IDX, IDX_H * IDX_D)
        var q = zeros(IDX_H * IDX_D)
        for i in range(IDX_H * IDX_D):
            q[i] = qy[i]
        var qraw = q.copy()
        var qn = self.f32p(p + "indexer.q_norm.weight")
        for h in range(IDX_H):
            var rs = rms_scale(q, h * IDX_D, IDX_D)
            for i in range(IDX_D):
                q[h * IDX_D + i] = q[h * IDX_D + i] * rs * qn[i]
            Self.rope(q, h * IDX_D, T - 1)
        var nb = T // IDX_R
        var sc = zeros(nb)
        for b in range(nb):
            var tot = Float32(0)
            for h in range(IDX_H):
                var d = Float32(0)
                for i in range(IDX_D):
                    d += self.ipool[ai][b * IDX_D + i] * q[h * IDX_D + i]
                tot = tot + max(d, Float32(0)) if h > 0 else max(d, Float32(0))
            sc[b] = tot
        var vis = self.vish.unsafe_ptr()
        for t in range(T):
            vis[t] = 1 if t >= nb * IDX_R else 0
        var budget = self.idxw - (T - nb * IDX_R)
        if env_on("Q4X_IDXDBG"):
            var hw = WPtr(unsafe_from_address=self.ix[p + "indexer.k_proj.weight"].addr)
            var cy = self.dl(self.curb, 0, H)
            var cur = zeros(H)
            for i in range(H):
                cur[i] = cy[i]
            var kd = Float32(0)
            for j in range(IDX_D):
                var acc = Float32(0)
                for i in range(H):
                    acc += bitcast[f32, 1](SIMD[DType.uint32, 1](UInt32(hw[j * H + i]) << 16))[0] * cur[i]
                kd = max(kd, abs(acc - self.ikr[ai][pos * IDX_D + j]))
            var qw = WPtr(unsafe_from_address=self.ix[p + "indexer.q_proj.weight"].addr)
            var qdiff = Float32(0)
            for j in range(IDX_H * IDX_D):
                var acc = Float32(0)
                for i in range(H):
                    acc += bitcast[f32, 1](SIMD[DType.uint32, 1](UInt32(qw[j * H + i]) << 16))[0] * cur[i]
                qdiff = max(qdiff, abs(acc - qraw[j]))
            var nvis = 0
            for t in range(T):
                nvis += Int(vis[t])
            var ssum = Float64(0)
            for b in range(nb):
                ssum += Float64(sc[b])
            print("IDXCHK", il, "T", T, "kproj_maxdiff", kd, "qproj_maxdiff", qdiff, "nvis", nvis, "score_sum", ssum, "ikr_rows", len(self.ikr[ai]) // IDX_D, "pool_blocks", len(self.ipool[ai]) // IDX_D)
            var srt = sc.copy()
            sort(srt)
            var cut = srt[nb - (budget + IDX_R - 1) // IDX_R]
            var zeros = 0
            var tied = 0
            for b in range(nb):
                zeros += 1 if sc[b] == 0 else 0
                tied += 1 if sc[b] == cut else 0
            print("IDX", il, "T", T, "blocks", nb, "budget_blocks", (budget + IDX_R - 1) // IDX_R, "zero_score", zeros, "cut", cut, "tied_at_cut", tied, "max", srt[nb - 1])
        var taken = List[Bool](length=nb, fill=False)
        while budget > 0:
            var best = -1
            for b in range(nb):
                if not taken[b] and (best < 0 or sc[b] > sc[best]):
                    best = b
            taken[best] = True
            for m in range(IDX_R):
                if budget > 0:
                    vis[best * IDX_R + m] = 1
                    budget -= 1
        if env_on("Q4X_IDXDBG"):
            var nsel = 0
            var sidx = 0
            var ssum = Float64(0)
            for b in range(nb):
                if taken[b]:
                    nsel += 1
                    sidx += b
                    ssum += Float64(sc[b])
            var nvis = 0
            for t in range(T):
                nvis += Int(vis[t])
            var qs = Float64(0)
            for v in q:
                qs += Float64(v)
            print("SEL", il, "T", T, "nsel", nsel, "sum_idx", sidx, "sel_score", ssum, "nvis", nvis, "qsum", qs, "pool_sum", vsum(self.ipool[ai]))
        self.ctx.enqueue_copy(dst_buf=self.visd.create_sub_buffer[u8](0, T), src_buf=self.vish.create_sub_buffer[u8](0, T))
        return 1

    def attn_layer(mut self, il: Int) raises:
        var p = "blk." + String(il) + "."
        var ai = ((il + 1) // 4 - 1 if il < NL else NATT) if (not self.loop_pass_banks or self.cur_pass == 0) else (NATT + (1 if self.mtp else 0) + (self.cur_pass - 1) * 4 + ((il - 12) // 4))
        var y = Self.da(self.yb, 0)
        var cur = Self.da(self.curb, 0)
        var Xc = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        _ = self.gemv(p + "attn_q.weight", Xc, y, YW)
        _ = self.gemv(p + "attn_k.weight", Xc, Self.da(self.yb, Y_K), YW)
        _ = self.gemv(p + "attn_v.weight", Xc, Self.da(self.yb, Y_K + NKV * HD), YW)
        var ts = Float32(ROPE_BASE) ** (Float32(-2.0) / NROT)
        var masked = self.indexer_vis(il, ai, self.kv0) if self.T == 1 and il < NL else 0
        var kc = Self.da(self.kcd, ai * self.kvmax * NKV * HD)
        var vc = Self.da(self.vcd, ai * self.kvmax * NKV * HD)
        var kc16 = HPtr(unsafe_from_address=Int(self.kcd16.unsafe_ptr()) + 2 * ai * self.kvmax * NKV * HD)
        var vc16 = HPtr(unsafe_from_address=Int(self.vcd16.unsafe_ptr()) + 2 * ai * self.kvmax * NKV * HD)
        for q0 in range(0, self.T, QS):
            var Q = min(QS, self.T - q0)
            var sst = IPtr(unsafe_from_address=Int(self.sstd.unsafe_ptr()) + 4 * q0)
            self.cnt("qkprep")
            if self.vis_on:
                if self.kvq == 1:
                    self.ctx.enqueue_function[amar_q4x_qkprep_mrope_kvbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc16, Int32(self.kv0 + q0), sst, Self.ia(self.pos3d), ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
                elif self.kvq == 2:
                    self.ctx.enqueue_function[amar_q4x_qkprep_mrope_kbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc, Int32(self.kv0 + q0), sst, Self.ia(self.pos3d), ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
                elif self.kvq == 3:
                    self.ctx.enqueue_function[amar_q4x_qkprep_mrope_vbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc16, Int32(self.kv0 + q0), sst, Self.ia(self.pos3d), ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
                else:
                    self.ctx.enqueue_function[amar_q4x_qkprep_mrope](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc, Int32(self.kv0 + q0), sst, Self.ia(self.pos3d), ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
            elif self.kvq == 1:
                self.ctx.enqueue_function[amar_q4x_qkprep_kvbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc16, Int32(self.kv0 + q0), sst, ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
            elif self.kvq == 2:
                self.ctx.enqueue_function[amar_q4x_qkprep_kbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc, Int32(self.kv0 + q0), sst, ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
            elif self.kvq == 3:
                self.ctx.enqueue_function[amar_q4x_qkprep_vbf16](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc16, Int32(self.kv0 + q0), sst, ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
            else:
                self.ctx.enqueue_function[amar_q4x_qkprep](Self.da(self.yb, q0 * YW), Int32(YW), self.fp(p + "attn_q_norm.weight"), self.fp(p + "attn_k_norm.weight"), Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc, Int32(self.kv0 + q0), sst, ts, Int32(NQ), Int32(NKV), grid_dim=(NQ + NKV, Q), block_dim=HD)
            if self.T > ATT_G_MIN:
                self.cnt("attn_g")
                if self.kvq == 1:
                    self.ctx.enqueue_function[amar_q4x_attn_g_kvbf16[NQ // NKV]](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc16, Self.da(self.scd, 0), Int32(self.kvmax), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, Q), block_dim=HD)
                elif self.kvq == 2:
                    self.ctx.enqueue_function[amar_q4x_attn_g_kbf16[NQ // NKV]](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc, Self.da(self.scd, 0), Int32(self.kvmax), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, Q), block_dim=HD)
                elif self.kvq == 3:
                    self.ctx.enqueue_function[amar_q4x_attn_g_vbf16[NQ // NKV]](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc16, Self.da(self.scd, 0), Int32(self.kvmax), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, Q), block_dim=HD)
                else:
                    self.ctx.enqueue_function[amar_q4x_attn_g[NQ // NKV]](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc, Self.da(self.scd, 0), Int32(self.kvmax), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, Q), block_dim=HD)
            elif self.T == 1 and masked == 0 and self.attsplit > 0 and self.kv0 + 1 >= self.attsplit:
                self.cnt("attn_sc")
                if self.kvq == 1:
                    self.ctx.enqueue_function[amar_q4x_attn_sc_kvbf16[NQ // NKV]](Self.da(self.qb, 0), Int32(NQ * HD), kc16, Self.da(self.scd, 0), Int32(self.kvmax), Int32(self.kv0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, (self.kv0 + 256) // 256), block_dim=256)
                elif self.kvq == 2:
                    self.ctx.enqueue_function[amar_q4x_attn_sc_kbf16[NQ // NKV]](Self.da(self.qb, 0), Int32(NQ * HD), kc16, Self.da(self.scd, 0), Int32(self.kvmax), Int32(self.kv0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, (self.kv0 + 256) // 256), block_dim=256)
                elif self.kvq == 3:
                    self.ctx.enqueue_function[amar_q4x_attn_sc_vbf16[NQ // NKV]](Self.da(self.qb, 0), Int32(NQ * HD), kc, Self.da(self.scd, 0), Int32(self.kvmax), Int32(self.kv0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, (self.kv0 + 256) // 256), block_dim=256)
                else:
                    self.ctx.enqueue_function[amar_q4x_attn_sc[NQ // NKV]](Self.da(self.qb, 0), Int32(NQ * HD), kc, Self.da(self.scd, 0), Int32(self.kvmax), Int32(self.kv0), sst, Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NKV, (self.kv0 + 256) // 256), block_dim=256)
                self.cnt("attn_sm")
                self.ctx.enqueue_function[amar_q4x_attn_sm](Self.da(self.scd, 0), Int32(self.kvmax), Int32(self.kv0), sst, grid_dim=NQ, block_dim=256)
                self.cnt("attn_out")
                if self.kvq == 1:
                    self.ctx.enqueue_function[amar_q4x_attn_out_kvbf16](Self.da(self.scd, 0), Int32(self.kvmax), vc16, Self.da(self.gb, 0), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr())), Int32(self.kv0), sst, Int32(NQ), Int32(NKV), grid_dim=(NQ, 4), block_dim=64)
                elif self.kvq == 2:
                    self.ctx.enqueue_function[amar_q4x_attn_out_kbf16](Self.da(self.scd, 0), Int32(self.kvmax), vc, Self.da(self.gb, 0), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr())), Int32(self.kv0), sst, Int32(NQ), Int32(NKV), grid_dim=(NQ, 4), block_dim=64)
                elif self.kvq == 3:
                    self.ctx.enqueue_function[amar_q4x_attn_out_vbf16](Self.da(self.scd, 0), Int32(self.kvmax), vc16, Self.da(self.gb, 0), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr())), Int32(self.kv0), sst, Int32(NQ), Int32(NKV), grid_dim=(NQ, 4), block_dim=64)
                else:
                    self.ctx.enqueue_function[amar_q4x_attn_out](Self.da(self.scd, 0), Int32(self.kvmax), vc, Self.da(self.gb, 0), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr())), Int32(self.kv0), sst, Int32(NQ), Int32(NKV), grid_dim=(NQ, 4), block_dim=64)
            else:
                self.cnt("attn")
                if self.kvq == 1:
                    self.ctx.enqueue_function[amar_q4x_attn_kvbf16](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc16, Self.da(self.scd, 0), Int32(self.kvmax), self.visd.unsafe_ptr(), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(masked), Int32(NQ), Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NQ, Q), block_dim=HD)
                elif self.kvq == 2:
                    self.ctx.enqueue_function[amar_q4x_attn_kbf16](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc16, vc, Self.da(self.scd, 0), Int32(self.kvmax), self.visd.unsafe_ptr(), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(masked), Int32(NQ), Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NQ, Q), block_dim=HD)
                elif self.kvq == 3:
                    self.ctx.enqueue_function[amar_q4x_attn_vbf16](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc16, Self.da(self.scd, 0), Int32(self.kvmax), self.visd.unsafe_ptr(), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(masked), Int32(NQ), Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NQ, Q), block_dim=HD)
                else:
                    self.ctx.enqueue_function[amar_q4x_attn](Self.da(self.qb, 0), Self.da(self.gb, 0), Int32(NQ * HD), kc, vc, Self.da(self.scd, 0), Int32(self.kvmax), self.visd.unsafe_ptr(), HPtr(unsafe_from_address=Int(self.xo.unsafe_ptr()) + 2 * q0 * OD), Int32(OD), Int32(self.kv0 + q0), sst, Int32(masked), Int32(NQ), Int32(NKV), 1 / sqrt(Float32(HD)), grid_dim=(NQ, Q), block_dim=HD)
            var a0 = max(self.T - self.atttail, q0)
            if self.atton and il == NL - 1 and a0 < q0 + Q:
                self.dump_rows(True, (a0 - q0) * NQ * HD, (q0 + Q - a0) * NQ * HD)
        _ = self.gemv(p + "attn_output.weight", TileTensor(self.xo, row_major(self.cap, Idx[OD])), cur, H)
        self.dd("attn_output", il, self.curb, 0, H, H)
        if self.atton and il == NL - 1:
            var r0 = max(self.T - self.atttail, 0)
            self.dump_rows(False, r0 * H, (self.T - r0) * H)
            self.attn += self.T - r0

    def dump_rows(mut self, q: Bool, off: Int, n: Int) raises:
        if n > self.cap * H:
            raise Error("q4x: Q4X_DUMP_ATT rows of " + String(n) + " floats exceed the host buffer; raise Q4X_TMAX or lower Q4X_DUMP_TAIL")
        self.ctx.enqueue_copy(dst_buf=self.hh.create_sub_buffer[f32](0, n), src_buf=(self.qb if q else self.curb).create_sub_buffer[f32](off, n))
        self.ctx.synchronize()
        self.att.write_bytes(Span[UInt8](unsafe_ptr=BPtr(unsafe_from_address=Int(self.hh.unsafe_ptr())), length=n * 4))

    def fetch(mut self, il: Int, id: Int) raises -> Int:
        var p = "blk." + String(il) + "."
        var rg = self.ix[p + "ffn_gate_exps.weight"]
        var ru = self.ix[p + "ffn_up_exps.weight"]
        var rd = self.ix[p + "ffn_down_exps.weight"]
        var gs = ggml_row_bytes(rg.gtype, H) * FF
        var us = ggml_row_bytes(ru.gtype, H) * FF
        var ds = ggml_row_bytes(rd.gtype, FF) * H
        var slot = self.slot
        var sl = self.victim()
        self.slot_key[sl] = il * NE + id
        self.slot_of[il * NE + id] = sl
        self.slot_table_h[il * NE + id] = Int32(sl)
        self.ctx.enqueue_copy(dst_buf=self.slot_table_d.create_sub_buffer[i32](il * NE + id, 1), src_buf=self.slot_table_h.create_sub_buffer[i32](il * NE + id, 1))
        self.misses += 1
        self.ebytes += gs + us + ds
        var mlog = getenv("Q4X_MISS_LOG", "")
        if mlog != "":
            with open(mlog, "a") as mf:
                mf.write(String(il) + " " + String(id) + "\n")
        comptime if LOGDE:
            if self.dov_v:
                var b = il * DOV_W
                var by = gs + us + ds
                self.dov_s[b + 3] += 1
                self.dov_s[b + 6] += by
                if self.dov_d[id] != 0:
                    self.dov_s[b + 4] += 1
                    self.dov_s[b + 7] += by
                if self.dov_p[id] != 0:
                    self.dov_s[b + 5] += 1
                    self.dov_s[b + 8] += by
        if self.mtron and self.mverify:
            self.mtr.write("M " + String(self.mtround) + " " + String(il) + " " + String(id) + " " + String(gs + us + ds) + "\n")
        if self.zc:
            var n = len(self.mpc)
            for i in range(3):
                var off = 0 if i == 0 else (gs if i == 1 else gs + us)
                var len_ = gs if i == 0 else (us if i == 1 else ds)
                var src = (rg.addr + id * gs) if i == 0 else ((ru.addr + id * us) if i == 1 else (rd.addr + id * ds))
                var dst = self.ec.create_sub_buffer[u8](sl * slot + off, len_)
                var sb = self.ev.create_sub_buffer[u8](src - self.ebase, len_)
                if n == 0:
                    self.ctx.enqueue_copy(dst_buf=dst, src_buf=sb)
                else:
                    var j = self.mpn % n
                    self.mpn += 1
                    self.mpc[j].enqueue_copy(dst_buf=dst, src_buf=sb)
                    self.mpu[j] = True
        else:
            var st = Int(self.eh.unsafe_ptr()) + (self.misses % TOPK) * slot
            _ = external_call["memcpy", Int](st, rg.addr + id * gs, gs)
            _ = external_call["memcpy", Int](st + gs, ru.addr + id * us, us)
            _ = external_call["memcpy", Int](st + gs + us, rd.addr + id * ds, ds)
            self.ctx.enqueue_copy(dst_buf=self.ec.create_sub_buffer[u8](sl * slot, gs + us + ds), src_buf=self.eh.create_sub_buffer[u8]((self.misses % TOPK) * slot, gs + us + ds))
        return sl

    def ram_take(mut self, key: Int, busy: Int, fresh: Bool, pin: Int) raises -> Int:
        """A RAM-tier slot for key. When every slot still has a copy pending, drains the stream once and retries."""
        var rs = self.pg[0].r_take(key, self.pdone, busy, fresh)
        if rs < 0:
            self.ctx.synchronize()
            self.pdone = pin
            rs = self.pg[0].r_take(key, self.pdone, busy, fresh)
        if rs < 0:
            raise Error("q4x: the RAM tier (Q4X_RAM_GB) has no slot free of pending reads; raise it")
        return rs

    def page_keys(mut self, keys: List[Int], kuse: List[Int], pin: Int) raises:
        """Makes every expert of `keys` (layer * NE + id) resident in a VRAM slot pinned at `pin` (in ffn the layer's
        router sequence, which is also the stream epoch: everything enqueued before it has run when self.pdone says so).
        Per wave: the SSD reads go out first and stay in flight while the VRAM slots are chosen, evicted experts are
        saved (exclusive tier) and the RAM hits are uploaded; each read is uploaded as it lands."""
        var slot = self.slot
        var rslot = self.xp[0].max_stride
        var miss = List[Int]()
        for i in range(len(keys)):
            var key = keys[i]
            self.pg[0].cnt[key] += kuse[i]
            self.pc[0] += kuse[i]
            var sl = self.pg[0].v_get(key)
            if sl >= 0:
                self.pg[0].v_touch(sl, pin)
                self.pc[1] += kuse[i]
            else:
                miss.append(key)
                if self.pg[0].r_get(key) >= 0:
                    self.pc[2] += kuse[i]
        var wave = min(self.ring[0].entries, max(1, (self.pg[0].nr - 8) // 4))
        var tags = List[Int]()
        var res = List[Int]()
        var w0 = 0
        while w0 < len(miss):
            var w1 = min(len(miss), w0 + wave)
            if w0 > 0:
                self.ctx.synchronize()
                self.pdone = pin
            for i in range(w0, w1):
                var hs = self.pg[0].r_get(miss[i])
                if hs >= 0:
                    self.pg[0].r_up(hs, PBIG)
            var t0 = perf_counter_ns()
            var isread = List[Bool]()
            var nread = 0
            for i in range(w0, w1):
                var key = miss[i]
                isread.append(self.pg[0].r_get(key) < 0)
                if isread[i - w0]:
                    var rs = self.ram_take(key, PBIG, False, pin)
                    var il = key // NE
                    self.ring[0].read(Int(self.xp[0].fd), self.rpa + rs * rslot, self.xp[0].stride[il], self.xp[0].rec_off(il, key % NE), i)
                    nread += 1
            if nread > 0:
                self.ring[0].enter(0)
            for i in range(w0, w1):
                var key = miss[i]
                var st = self.xp[0].payload(key // NE)
                var sl = self.pg[0].v_take(key, pin)
                if sl < 0:
                    raise Error("q4x: every VRAM expert slot is in use by this layer; raise Q4X_ECACHE_GB")
                var x = self.pg[0].ev
                if x >= 0:
                    var xs = self.pg[0].r_get(x)
                    if xs >= 0:
                        self.pg[0].r_keep(xs)
                    elif self.victims:
                        var vs = self.ram_take(x, pin, True, pin)
                        var xb = self.xp[0].payload(x // NE)
                        self.ctx.enqueue_copy(dst_buf=self.rp.create_sub_buffer[u8](vs * rslot, xb), src_buf=self.ec.create_sub_buffer[u8](sl * slot, xb))
                        self.pc[6] += xb
                if not isread[i - w0]:
                    var rs = self.pg[0].r_get(key)
                    self.ctx.enqueue_copy(dst_buf=self.ec.create_sub_buffer[u8](sl * slot, st), src_buf=self.rp.create_sub_buffer[u8](rs * rslot, st))
                    self.pg[0].r_busy[rs] = pin
                    self.pc[5] += st
                self.misses += 1
                self.ebytes += st
            var left = nread
            while left > 0:
                self.ring[0].enter(1)
                tags.clear()
                res.clear()
                var n = self.ring[0].reap(tags, res)
                for j in range(n):
                    var key = miss[tags[j]]
                    var il = key // NE
                    var st = self.xp[0].stride[il]
                    if res[j] != st:
                        raise Error("q4x: read of layer " + String(il) + " expert " + String(key % NE) + " returned " + String(res[j]) + " of " + String(st) + " bytes")
                    var rs = self.pg[0].r_get(key)
                    if self.pchk and not self.xp[0].check(il, key % NE, self.rpa + rs * rslot):
                        raise Error("q4x: checksum mismatch in the record of layer " + String(il) + " expert " + String(key % NE))
                    var sl = self.pg[0].v_get(key)
                    var pl = self.xp[0].payload(il)
                    self.ctx.enqueue_copy(dst_buf=self.ec.create_sub_buffer[u8](sl * slot, pl), src_buf=self.rp.create_sub_buffer[u8](rs * rslot, pl))
                    self.pg[0].r_busy[rs] = pin
                    self.pc[3] += 1
                    self.pc[4] += st
                    self.pc[5] += pl
                left -= n
            if nread > 0:
                self.pc[7] += Int(perf_counter_ns() - t0)
            w0 = w1

    def page_preload(mut self) raises:
        """Reads the hot-expert profile; preloads VRAM (WARM_PCT of its slots), then the RAM tier, hottest first."""
        if self.prof_path == "" or not exists(self.prof_path):
            return
        var cnt = xp_profile_read(self.prof_path, NL, NE)
        var order = xp_rank(cnt, NL, NE)
        self.pg[0].cnt = cnt.copy()
        if getenv("Q4X_PRELOAD", "1") == "0":
            print("q4x: profile", self.prof_path, len(order), "experts, preload off")
            return
        var t0 = perf_counter_ns()
        var rslot = self.xp[0].max_stride
        var keys = List[Int]()
        var zero = List[Int]()
        var i = 0
        while i < len(order) and i < self.pg[0].nv * WARM_PCT // 100:
            keys.append(order[i])
            zero.append(0)
            i += 1
        self.page_keys(keys, zero, 0)
        self.ctx.synchronize()
        self.pdone = 0
        var nrt = self.pg[0].nr - 64
        var n = 0
        var tags = List[Int]()
        var res = List[Int]()
        while i < len(order) and n < nrt:
            var w = 0
            while w < 64 and i < len(order) and n < nrt:
                var key = order[i]
                i += 1
                if self.pg[0].resident(key) != 0:
                    continue
                var rs = self.ram_take(key, PBIG, True, 0)
                self.ring[0].read(Int(self.xp[0].fd), self.rpa + rs * rslot, self.xp[0].stride[key // NE], self.xp[0].rec_off(key // NE, key % NE), rs)
                w += 1
                n += 1
            tags.clear()
            res.clear()
            self.ring[0].drain(tags, res)
            for j in range(len(tags)):
                var key = self.pg[0].r_key[tags[j]]
                if res[j] != self.xp[0].stride[key // NE]:
                    raise Error("q4x: preload read of layer " + String(key // NE) + " expert " + String(key % NE) + " returned " + String(res[j]) + " bytes")
                self.pg[0].r_busy[tags[j]] = 0
                self.pc[4] += self.xp[0].stride[key // NE]
        print("q4x: preload", len(keys), "VRAM +", n, "RAM experts from", self.prof_path, "ssd_gb", Float64(self.pc[4]) / 1e9, "s", Float64(perf_counter_ns() - t0) / 1e9)
        for k in range(len(self.pc)):
            self.pc[k] = 0
        self.misses = 0
        self.ebytes = 0

    def page_report(mut self, ntok: Int) raises:
        """One line per request (pass); rewrites the profile."""
        if not self.paged:
            return
        var n = Float64(max(ntok, 1))
        var u = Float64(max(self.pc[0], 1))
        print("paging tokens", ntok, "vram_hit_pct", 100.0 * Float64(self.pc[1]) / u, "ram_hit_pct", 100.0 * Float64(self.pc[2]) / u, "ssd_reads", self.pc[3],
            "ssd_mb_per_token", Float64(self.pc[4]) / 1048576.0 / n, "h2d_mb_per_token", Float64(self.pc[5]) / 1048576.0 / n, "d2h_mb_per_token", Float64(self.pc[6]) / 1048576.0 / n,
            "disk_wait_ms_per_token", Float64(self.pc[7]) / 1e6 / n, "vram_used", self.pg[0].v_used, "ram_used", self.pg[0].r_used)
        if self.prof_path != "":
            xp_profile_write(self.prof_path, self.pg[0].cnt, NL, NE)

    def ple_touch(self) raises:
        """P5: the per-layer embedding rows of a forward depend on token ids only, so their pages are requested
        (madvise WILLNEED, asynchronous) before layer 0 instead of faulting one by one in ple_rows."""
        var g = self.ix.gguf.int_arrays.copy()
        var mult = g["qwen4exp.ple.layer_multipliers"].copy()
        var offs = g["qwen4exp.ple.head_offsets"].copy()
        var voc = g["qwen4exp.ple.head_vocab_sizes"].copy()
        var r = self.ix["per_layer_token_embd.weight"]
        var rb = ggml_row_bytes(r.gtype, PLE_DIM)
        var n0 = len(self.toks) - self.T
        var sst = self.ssth.unsafe_ptr()
        for t in range(self.T):
            var end = n0 + t + 1
            var start = Int(sst[t]) if self.S > 1 else 0
            var ctxt = List[UInt64]()
            ctxt.append(UInt64(self.toks[end - 1]))
            var cut = False
            for s in range(1, 3):
                var tk = -1 if cut or end - 1 - s < start else self.toks[end - 1 - s]
                cut = cut or tk < 0 or tk == PLE_EOS
                ctxt.append(UInt64(PLE_EOS) if cut else UInt64(tk))
            for ng in range(2, 4):
                var mixed = ctxt[0] * UInt64(mult[0])
                for j in range(1, ng):
                    mixed ^= ctxt[j] * UInt64(mult[j])
                for gi in range(8):
                    var hi = (ng - 2) * 8 + gi
                    var a = r.addr + (Int(mixed % UInt64(voc[hi])) + offs[hi]) * rb
                    var p0 = a // 4096 * 4096
                    _ = external_call["madvise", Int32](p0, (a + rb + 4095) // 4096 * 4096 - p0, Int32(3))

    def ffn(mut self, il: Int) raises:
        var p = "blk." + String(il) + "."
        var T = self.T
        var R = 1 if T == 1 else PF_R
        self.fmv(p + "ffn_gate_inp.weight", Self.da(self.curb, 0), H, Self.da(self.yb, 0), YW, p + "ffn_gate_inp_shexp.weight")
        self.seq += 1
        var bell = IPtr(unsafe_from_address=self.bell)
        var cpu = self.cpumax > 0
        # CUDA host-mapped atomics are slower than the explicit device path.
        var use_bell = T <= 64 and not cpu and not RT_CUDA
        var sel = bell if use_bell else Self.ia(self.selb)
        self.cnt("router")
        if not self.nosync:
            self.ctx.enqueue_memset(self.miss_flag_d.create_sub_buffer[i32](0, 1), 0)
        self.ctx.enqueue_function[amar_q4x_router_lookup[NE]](Self.da(self.yb, 0), Int32(YW), sel, Self.da(self.wtsb, 0), self.seq, Int32(TOPK), Self.da(self.kbias, il * NE), Int32(1 if self.keepon else 0), Self.ia(self.slot_table_d), Int32(il), Self.ia(self.sel_slots_d), Self.ia(self.miss_flag_d), grid_dim=T, block_dim=NE)
        var Xc = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        var sgn = p + "ffn_gate_shexp.weight"
        var sun = p + "ffn_up_shexp.weight"
        var fused_shexp = T <= 4 and not self.nofuse and self.ix[sgn].gtype == 8 and self.ix[sun].gtype == 8 and sgn not in self.fskip and sun not in self.fskip
        if fused_shexp:
            if T == 1:
                self.shexp_gu_q80[1](Xc, sgn, sun)
            elif T == 2:
                self.shexp_gu_q80[2](Xc, sgn, sun)
            elif T == 3:
                self.shexp_gu_q80[3](Xc, sgn, sun)
            else:
                self.shexp_gu_q80[4](Xc, sgn, sun)
        var f0 = self.tick_prof()
        var rg = self.ix[p + "ffn_gate_exps.weight"]
        var ru = self.ix[p + "ffn_up_exps.weight"]
        var rd = self.ix[p + "ffn_down_exps.weight"]
        var gb = ggml_row_bytes(rg.gtype, H)
        var ub = ggml_row_bytes(ru.gtype, H)
        var db = ggml_row_bytes(rd.gtype, FF)
        if rg.gtype != ru.gtype or gb != ub:
            raise Error("q4x: gate and up experts of layer " + String(il) + " differ in type")
        var gs = gb * FF
        var us = ub * FF
        var G = T * TOPK
        var dbs = Int(self.stgd.unsafe_ptr())
        var td = dbs
        var tiles = dbs + STG_TAB + 8 * G
        var xmd = dbs + STG_TAB
        var ymd = dbs + STG_TAB + 4 * G
        var nt = 0
        var fast_hit = False
        var crow = List[Int]()
        var cg = List[Int]()
        var cu = List[Int]()
        var cd = List[Int]()
        var cx = List[Int]()
        var cy = List[Int]()
        var f1 = f0
        var f2 = f0
        if T == 1 and use_bell and not self.paged and not self.dump and not self.tron and not (self.mtron and self.mverify) and not self.force_slow:
            self.ctx.enqueue_function[amar_q4x_build_tiles](
                Self.ia(self.sel_slots_d),
                LPtr(unsafe_from_address=dbs),
                IPtr(unsafe_from_address=tiles),
                IPtr(unsafe_from_address=xmd),
                IPtr(unsafe_from_address=ymd),
                Int32(T), Int32(TOPK), Int64(self.slot), Int64(gs), Int32(NE),
                Self.ia(self.miss_flag_d),
                grid_dim=1, block_dim=1,
            )
            if self.nosync:
                fast_hit = True
                nt = G
                f1 = self.tick_prof()
                f2 = f1
            else:
                self.ctx.enqueue_copy(dst_buf=self.selh.create_sub_buffer[i32](0, 1), src_buf=self.miss_flag_d)
                self.ctx.synchronize()
                if self.selh[0] == 0:
                    fast_hit = True
                    nt = G
                    f1 = self.tick_prof()
                    f2 = f1
        if not fast_hit:
            var sp = bell
            if cpu:
                self.ctx.enqueue_copy(dst_buf=self.hh.create_sub_buffer[f32](0, T * H), src_buf=self.curb.create_sub_buffer[f32](0, T * H))
            if use_bell:
                var t0 = perf_counter_ns()
                for tk in range(T):
                    var bp = bell.unsafe_offset(tk * Q4X_SEL)
                    while bp.unsafe_load[volatile=True]() < self.seq:
                        if perf_counter_ns() - t0 > BELL_TIMEOUT_NS:
                            var b0 = bp.unsafe_load[volatile=True]()
                            var ts = perf_counter_ns()
                            self.ctx.synchronize()
                            var b1 = bp.unsafe_load[volatile=True]()
                            print("q4x: DOORBELL layer", il, "tk", tk, "seq", self.seq, "bell", b0, "-> after synchronize", b1, "sync s", Float64(perf_counter_ns() - ts) / 1e9, "token", len(self.toks))
                            if b1 < self.seq:
                                raise Error("q4x: router doorbell of layer " + String(il) + " did not ring within 5 s (seq " + String(self.seq) + ")")
            else:
                self.ctx.enqueue_copy(dst_buf=self.selh.create_sub_buffer[i32](0, T * Q4X_SEL), src_buf=self.selb.create_sub_buffer[i32](0, T * Q4X_SEL))
                self.ctx.synchronize()
                sp = IPtr(unsafe_from_address=Int(self.selh.unsafe_ptr()))
            var cnt = List[Int](length=NE + 1, fill=0)
            for t in range(T):
                if self.mtron and self.mverify:
                    var mtline = "V " + String(self.mtround) + " " + String(il) + " " + String(t)
                    for j in range(TOPK):
                        mtline += " " + String(Int(sp[unsafe_offset=t * Q4X_SEL + 1 + j]))
                    self.mtr.write(mtline + "\n")
                if self.tron:
                    var line = String(il)
                    for j in range(TOPK):
                        line += " " + String(Int(sp[unsafe_offset=t * Q4X_SEL + 1 + j]))
                    self.tr.write(line + "\n")
                for j in range(TOPK):
                    cnt[Int(sp[unsafe_offset=t * Q4X_SEL + 1 + j]) + 1] += 1
            var nu = 0
            var gi = List[Int](length=NE, fill=-1)
            for e in range(NE):
                if cnt[e + 1] > 0:
                    gi[e] = nu
                    nu += 1
                cnt[e + 1] += cnt[e]
            comptime if LOGDE:
                if self.dov_v:
                    var b = il * DOV_W
                    for e in range(NE):
                        if gi[e] >= 0:
                            self.dov_s[b] += 1
                            if self.dov_d[e] != 0:
                                self.dov_s[b + 1] += 1
                            if self.dov_p[e] != 0:
                                self.dov_s[b + 2] += 1
            if nu + TOPK > len(self.slot_key):
                raise Error("q4x: layer " + String(il) + " routes to " + String(nu) + " experts, the cache has " + String(len(self.slot_key)) + " slots; raise Q4X_ECACHE_GB")
            var fillp = cnt.copy()
            var sb = Int(self.stgh.unsafe_ptr())
            var xm = IPtr(unsafe_from_address=sb + STG_TAB)
            var ym = IPtr(unsafe_from_address=sb + STG_TAB + 4 * G)
            for t in range(T):
                for j in range(TOPK):
                    var e = Int(sp[unsafe_offset=t * Q4X_SEL + 1 + j])
                    xm[fillp[e]] = Int32(t)
                    ym[fillp[e]] = Int32(t * TOPK + j)
                    fillp[e] += 1
            f1 = self.tick_prof()
            if self.paged:
                if cpu:
                    raise Error("q4x: Q4X_CPUMISS does not run with Q4X_PACK")
                var keys = List[Int]()
                var kuse = List[Int]()
                for e in range(NE):
                    if gi[e] >= 0:
                        keys.append(il * NE + e)
                        kuse.append(cnt[e + 1] - cnt[e])
                self.pdone = Int(self.seq) - 1
                self.page_keys(keys, kuse, Int(self.seq))
            var tl = IPtr(unsafe_from_address=sb + STG_TAB + 8 * G)
            var tb = LPtr(unsafe_from_address=sb)
            var ncpu = 0
            var staged = 0
            for e in range(NE):
                if gi[e] < 0:
                    continue
                if ncpu < self.cpumax and il * NE + e not in self.slot_of:
                    ncpu += 1
                    for q in range(cnt[e], cnt[e + 1]):
                        cg.append(rg.addr + e * gs)
                        cu.append(ru.addr + e * us)
                        cd.append(rd.addr + e * ggml_row_bytes(rd.gtype, FF) * H)
                        cx.append(Int(self.hh.unsafe_ptr()) + 4 * Int(xm[q]) * H)
                        cy.append(Int(self.cpuy.unsafe_ptr()) + 4 * len(crow) * H)
                        crow.append(Int(ym[q]))
                    continue
                for r0 in range(cnt[e], cnt[e + 1], R):
                    tl[nt * 4] = Int32(gi[e])
                    tl[nt * 4 + 1] = Int32(r0)
                    tl[nt * 4 + 2] = Int32(min(R, cnt[e + 1] - r0))
                    nt += 1
                var key = il * NE + e
                var sl: Int
                if self.paged:
                    sl = self.pg[0].v_get(key)
                elif key in self.slot_of:
                    sl = self.slot_of[key]
                else:
                    if not self.zc:
                        if staged == TOPK:
                            self.ctx.synchronize()
                            staged = 0
                        staged += 1
                    sl = self.fetch(il, e)
                if not self.paged:
                    self.slot_ref[sl] = True
                    self.slot_epoch[sl] = self.seq
                tb[2 * gi[e]] = Int64(sl * self.slot)
                tb[2 * gi[e] + 1] = Int64(sl * self.slot + gs)
                tb[2 * NE + gi[e]] = Int64(sl * self.slot + gs + us)
            for j in range(len(self.mpc)):
                if self.mpu[j]:
                    self.mpc[j].stream().record_event(self.mpe[j])
                    self.ctx.stream().enqueue_wait_for(self.mpe[j])
                    self.mpu[j] = False
            var used = STG_TAB + 8 * G + 16 * nt
            self.cnt("copy ffn_staging")
            self.ctx.enqueue_copy(dst_buf=self.stgd.create_sub_buffer[u8](0, used), src_buf=self.stgh.create_sub_buffer[u8](0, used))
            f2 = self.tick_prof()
        var ec = Int(self.ec.unsafe_ptr())
        var cur = Self.da(self.curb, 0)
        self.rl("experts_gateup")
        self.gemm(Xc, rg.gtype, ec, td, tiles, nt, xmd, 0, Int(self.yeu.unsafe_ptr()), 2 * FF, H, 2 * FF, FF, gb)
        if not fused_shexp:
            _ = self.gemv(sgn, Xc, Self.da(self.yb, Y_SG), YW)
            _ = self.gemv(sun, Xc, Self.da(self.yb, Y_SU), YW)
        self.cnt("swiglu")
        self.ctx.enqueue_function[amar_q4x_swiglu](Self.da(self.yeu, 0), Self.ha(self.xexp), Int32(FF), Int32(G * FF), Self.da(self.yb, Y_SG), Self.da(self.yb, Y_SU), Int32(YW), Self.ha(self.xsh), Int32(FF), Int32(T * FF), Int32(FF), grid_dim=(G * FF + T * FF + 255) // 256, block_dim=256)
        self.rl("experts_down")
        self.gemm(TileTensor(self.xexp, row_major(self.cap * TOPK, Idx[FF])), rd.gtype, ec, td + 8 * 2 * NE, tiles, nt, 0, ymd, Int(self.ydn.unsafe_ptr()), H, FF, H, H, db)
        _ = self.gemv(p + "ffn_down_shexp.weight", TileTensor(self.xsh, row_major(self.cap, Idx[FF])), Self.da(self.yb, Y_SD), YW)
        if len(crow) > 0:
            if rg.gtype != 42 or rd.gtype != 42:
                raise Error("q4x: Q4X_CPUMISS computes Q2_0 experts only, layer " + String(il) + " has types " + String(rg.gtype) + "/" + String(rd.gtype))
            cpu_experts(len(crow), cg, cu, cd, cx, cy, FPtr(unsafe_from_address=Int(self.cpus.unsafe_ptr())), H, FF)
            self.cpun += len(crow)
            for i in range(len(crow)):
                self.ctx.enqueue_copy(dst_buf=self.ydn.create_sub_buffer[f32](crow[i] * H, H), src_buf=self.cpuy.create_sub_buffer[f32](i * H, H))
        if self.nofuse or self.dump:
            self.ffn_sum()
        else:
            self.pend_ffn = True
        var f3 = self.tick_prof()
        self.prof[4] += f1 - f0
        self.prof[5] += f2 - f1
        self.prof[6] += f3 - f2
        self.dd("ffn_out", il, self.curb, 0, H, H)

    def ple_rows(self, end: Int, start: Int, mut emb: Vec, off: Int) raises:
        var g = self.ix.gguf.int_arrays.copy()
        var mult = g["qwen4exp.ple.layer_multipliers"].copy()
        var offs = g["qwen4exp.ple.head_offsets"].copy()
        var voc = g["qwen4exp.ple.head_vocab_sizes"].copy()
        var ctxt = List[UInt64]()
        ctxt.append(UInt64(self.toks[end - 1]))
        var cut = False
        for s in range(1, 3):
            var t = -1 if cut or end - 1 - s < start else self.toks[end - 1 - s]
            cut = cut or t < 0 or t == PLE_EOS
            ctxt.append(UInt64(PLE_EOS) if cut else UInt64(t))
        var r = self.ix["per_layer_token_embd.weight"]
        var rb = ggml_row_bytes(r.gtype, PLE_DIM)
        var kv = SIMD[DType.int8, 16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
        for ng in range(2, 4):
            var mixed = ctxt[0] * UInt64(mult[0])
            for j in range(1, ng):
                mixed ^= ctxt[j] * UInt64(mult[j])
            for gi in range(8):
                var hi = (ng - 2) * 8 + gi
                var row = Int(mixed % UInt64(voc[hi])) + offs[hi]
                var bp = BPtr(unsafe_from_address=r.addr + row * rb)
                if r.gtype == 30:
                    for j in range(PLE_DIM):
                        var u = UInt16(bp[2 * j]) | (UInt16(bp[2 * j + 1]) << 8)
                        emb[off + hi * PLE_DIM + j] = bitcast[DType.bfloat16, 1](SIMD[DType.uint16, 1](u)).cast[f32]()[0]
                else:
                    for b in range(PLE_DIM // 32):
                        if r.gtype == 6:
                            var dh = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](UInt16(bp[b * 22]) | (UInt16(bp[b * 22 + 1]) << 8))).cast[f32]()[0]
                            var qh = UInt32(bp[b * 22 + 2]) | (UInt32(bp[b * 22 + 3]) << 8) | (UInt32(bp[b * 22 + 4]) << 16) | (UInt32(bp[b * 22 + 5]) << 24)
                            for j in range(16):
                                var q = Int(bp[b * 22 + 6 + j])
                                var x0 = (q & 0x0F) | (Int((qh >> UInt32(j)) & 1) << 4)
                                var x1 = (q >> 4) | (Int((qh >> UInt32(j + 16)) & 1) << 4)
                                emb[off + hi * PLE_DIM + b * 32 + j] = dh * Float32(x0 - 16)
                                emb[off + hi * PLE_DIM + b * 32 + j + 16] = dh * Float32(x1 - 16)
                        else:
                            var dh = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](UInt16(bp[b * 18]) | (UInt16(bp[b * 18 + 1]) << 8))).cast[f32]()[0]
                            for j in range(16):
                                var q = Int(bp[b * 18 + 2 + j])
                                emb[off + hi * PLE_DIM + b * 32 + j] = dh * Float32(kv[q & 15])
                                emb[off + hi * PLE_DIM + b * 32 + j + 16] = dh * Float32(kv[q >> 4])

    def ple(mut self) raises:
        var p = "blk." + String(PLE_L) + "."
        var T = self.T
        var emb = zeros(T * H)
        var n0 = len(self.toks) - T
        var sst = self.ssth.unsafe_ptr()
        for t in range(T):
            self.ple_rows(n0 + t + 1, Int(sst[t]) if self.S > 1 else 0, emb, t * H)
        self.d("ple_embd", -1, emb)
        var xp = self.xh.unsafe_ptr()
        for i in range(T * H):
            xp[i] = emb[i].cast[bf16]()
        self.cnt("copy ple_emb")
        self.ctx.enqueue_copy(dst_buf=self.xcur.create_sub_buffer[bf16](0, T * H), src_buf=self.xh.create_sub_buffer[bf16](0, T * H))
        var y = Self.da(self.yb, 0)
        var Xc = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        var nk = self.gemv(p + "ple_key.weight", Xc, y, YW)
        _ = self.gemv(p + "ple_value.weight", Xc, Self.da(self.yb, nk), YW)
        var pled = Self.da(self.ydn, 0)
        self.gnorm(y, YW, p + "ple_norm_key.weight", pled, 0)
        self.gnorm_res(p + "ple_norm_query.weight", Self.da(self.xnb, 0))
        self.cnt("ple_gate")
        self.ctx.enqueue_function[amar_q4x_ple_gate](pled, Self.da(self.xnb, 0), Self.da(self.yb, nk), Int32(YW), pled, Self.da(self.smb, SM_GTS), Int32(SMW), grid_dim=(HC, T), block_dim=256)
        self.dd("ple_gate", PLE_L, self.smb, SM_GTS, HC, SMW)
        self.gnorm(pled, HCD, p + "ple_norm_conv.weight", Self.da(self.xnb, 0), 0)
        var hist = Self.da(self.histd, 0) if self.S == 1 else Self.da(self.hists, 0)
        if self.S > 1:
            self.hists.enqueue_fill(0)
        self.cnt("ple_conv")
        self.ctx.enqueue_function[amar_q4x_ple_conv](Self.da(self.xnb, 0), pled, self.fp(p + "ple_conv1d.weight"), hist, Self.da(self.rb, 0), Self.ia(self.seqsd), Int32(self.rc) if self.S == 1 else Int32(0), Int32(self.rw) if self.S == 1 else Int32(1), grid_dim=(HCD // 256, self.S), block_dim=256)

    def tick_prof(mut self) raises -> Int:
        if self.psync:
            self.ctx.synchronize()
        return Int(perf_counter_ns())

    def set_rows(mut self, T: Int, seqlen: Int) raises:
        var sh = self.ssth.unsafe_ptr()
        var qh = self.seqsh.unsafe_ptr()
        for t in range(T):
            sh[t] = Int32(t // seqlen * seqlen)
        for s in range(self.S):
            qh[2 * s] = Int32(s * seqlen)
            qh[2 * s + 1] = Int32(min((s + 1) * seqlen, T))
        self.cnt("copy set_rows")
        self.cnt("copy set_rows")
        self.cnt("copy set_rows")
        self.ctx.enqueue_copy(dst_buf=self.sstd.create_sub_buffer[i32](0, T), src_buf=self.ssth.create_sub_buffer[i32](0, T))
        self.ctx.enqueue_copy(dst_buf=self.seqsd.create_sub_buffer[i32](0, 2 * self.S), src_buf=self.seqsh.create_sub_buffer[i32](0, 2 * self.S))
        var R = 1 if T == 1 else PF_R
        var dt = self.dth.unsafe_ptr()
        self.ndt = (T + R - 1) // R
        for i in range(self.ndt):
            dt[i * 4] = 0
            dt[i * 4 + 1] = Int32(i * R)
            dt[i * 4 + 2] = Int32(min(R, T - i * R))
        self.ctx.enqueue_copy(dst_buf=self.dtd.create_sub_buffer[i32](0, 4 * self.ndt), src_buf=self.dth.create_sub_buffer[i32](0, 4 * self.ndt))

    def forward(mut self, ids: List[Int], seqlen: Int) raises:
        var T = len(ids)
        if T > self.cap:
            raise Error("q4x: batch of " + String(T) + " tokens exceeds the batch cap " + String(self.cap) + " (Q4X_PREFILL=1 sizes it to Q4X_TMAX)")
        var s_check = (T + seqlen - 1) // seqlen
        if self.loop_pass_banks and self.loop_depth > 1 and s_check > 1:
            raise Error("q4x: Q4X_LOOP_PASS_BANKS=1 does not support S>1 batched prefill yet")
        self.T = T
        self.S = s_check
        if self.S > SMAX:
            raise Error("q4x: " + String(self.S) + " sequences in one batch, cap " + String(SMAX))
        var ih = self.idsh.unsafe_ptr()
        for t in range(T):
            ih[t] = Int32(ids[t])
        self.cnt("copy ids")
        self.ctx.enqueue_copy(dst_buf=self.idsd.create_sub_buffer[i32](0, T), src_buf=self.idsh.create_sub_buffer[i32](0, T))
        self.set_rows(T, seqlen)
        if self.ple_pf:
            self.ple_touch()
        self.embed()
        for il in range(NL):
            if il == PLE_L:
                if self.pend_ffn:
                    self.ffn_sum()
                    self.pend_ffn = False
                var tp0 = perf_counter_ns()
                self.ple()
                self.prof[7] += Int(perf_counter_ns() - tp0)
            if il == 12 and self.loop_depth > 1 and self.loop_mix_on:
                self.ctx.enqueue_copy(
                    dst_buf=self.loop_anchor.create_sub_buffer[f32](0, T * HCD),
                    src_buf=self.rb.create_sub_buffer[f32](0, T * HCD),
                )
            self.run_layer(il)
            if self.dflash_on and (il == 19 or il == 23 or il == 27 or il == 31 or il == 35):
                var tap_i = 0 if il == 19 else (1 if il == 23 else (2 if il == 27 else (3 if il == 31 else 4)))
                var n = self.T
                if n > self.dflash_tap_rows:
                    n = self.dflash_tap_rows
                var src_row = self.T - n
                # store last n rows (n<=SM=8) for dflash gather/inject
                self.ctx.enqueue_copy(
                    dst_buf=self.dflash_taps.create_sub_buffer[f32](tap_i * self.dflash_tap_rows * H, n * H),
                    src_buf=self.curb.create_sub_buffer[f32](src_row * H, n * H),
                )
            if il == 27 and self.loop_depth > 1:
                if self.loop_mix_on:
                    self.ctx.enqueue_copy(
                        dst_buf=self.loop_sprev.create_sub_buffer[f32](0, T * HCD),
                        src_buf=self.rb.create_sub_buffer[f32](0, T * HCD),
                    )
                for p in range(1, self.loop_depth):
                    if self.loop_pass_banks:
                        self.cur_pass = p
                    if self.loop_mix_on:
                        self.loop_entry(p)
                    for jl in range(12, 28):
                        if self.loop_mix_on and (jl == 15 or jl == 19 or jl == 23 or jl == 27):
                            var m_idx = 0 if jl == 15 else 1 if jl == 19 else 2 if jl == 23 else 3
                            self.loop_mixer(p, m_idx)
                        self.run_layer(jl)
                    if self.loop_mix_on and p + 1 < self.loop_depth:
                        self.ctx.enqueue_copy(
                            dst_buf=self.loop_sprev.create_sub_buffer[f32](0, T * HCD),
                            src_buf=self.rb.create_sub_buffer[f32](0, T * HCD),
                        )
                self.cur_pass = 0
        self.hc_mix("output_hc_", -1)
        self.dd("result_norm", -1, self.curb, 0, H, H)
        if self.hidon:
            var r0 = T - self.hidtail if 0 < self.hidtail < T else 0
            var n = T - r0
            self.ctx.enqueue_copy(dst_buf=self.hh.create_sub_buffer[f32](0, n * H), src_buf=self.curb.create_sub_buffer[f32](r0 * H, n * H))
            self.ctx.synchronize()
            var src = self.hh.unsafe_ptr()
            if self.hidf32:
                self.hid.write_bytes(Span[UInt8](unsafe_ptr=BPtr(unsafe_from_address=Int(src)), length=n * H * 4))
            else:
                var xp = self.xh.unsafe_ptr()
                for i in range(n * H):
                    xp[i] = src[i].cast[bf16]()
                self.hid.write_bytes(Span[UInt8](unsafe_ptr=BPtr(unsafe_from_address=Int(xp)), length=n * H * 2))
            self.hidn += n
            with open(self.hidpath + ".n", "w") as f:
                f.write(String(self.hidn) + "\n")

    def dflash_inject_window(mut self, pos0: Int, n: Int) raises:
        comptime if not RT_CUDA:
            if not self.dflash_on or n <= 0:
                return
            var posv = List[Int]()
            for i in range(n):
                posv.append(pos0 + i)
            var feat = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.dflash_taps.unsafe_ptr()))
            self.df[0].inject(self.ctx, feat, posv, Optional[DeviceBuffer[f32]](self.dflash_taps))

    def capture_taps(mut self, tok: Int, pos: Int) raises:
        self.kv0 = pos
        var one = List[Int]()
        one.append(tok)
        self.forward(one, 1)

    def logits(mut self) raises -> Vec:
        var t1 = self.dth.unsafe_ptr()
        t1[0] = 0
        t1[1] = Int32(self.T - 1)
        t1[2] = 1
        self.cnt("copy logits_row")
        self.ctx.enqueue_copy(dst_buf=self.t1d, src_buf=self.dth.create_sub_buffer[i32](0, 4))
        var r = self.ix["output.weight"]
        self.rl("output")
        self.launch[1](TileTensor(self.xcur, row_major(self.cap, Idx[H])), r.gtype, Int(self.wd.unsafe_ptr()) + self.woff["output.weight"], Int(self.ztab.unsafe_ptr()), Int(self.t1d.unsafe_ptr()), 1, 0, 0, Int(self.lgd.unsafe_ptr()), 0, r.dims[0], r.dims[1], r.dims[1], ggml_row_bytes(r.gtype, r.dims[0]))
        var y = self.dl(self.lgd, 0, VOCAB)
        var lg = zeros(VOCAB)
        for i in range(VOCAB):
            lg[i] = y[i]
        self.d("result_output", -1, lg)
        if self.dump:
            print("L", lg[0], lg[1], lg[2], lg[VOCAB - 3], lg[VOCAB - 2], lg[VOCAB - 1])
        return lg^

    def step(mut self, tok: Int) raises -> Vec:
        var pos = len(self.toks)
        if pos >= self.kvmax:
            raise Error("q4x: position " + String(pos) + " exceeds Q4X_TMAX " + String(self.kvmax))
        self.toks.append(tok)
        self.kv0 = pos
        var one = List[Int]()
        one.append(tok)
        self.forward(one, 1)
        self.dn += 1
        self.rc = (self.rc + 1) % self.rw
        return self.logits()

    def step_id(mut self, tok: Int) raises -> Int:
        var pos = len(self.toks)
        if pos >= self.kvmax:
            raise Error("q4x: position " + String(pos) + " exceeds Q4X_TMAX " + String(self.kvmax))
        self.toks.append(tok)
        self.kv0 = pos
        var one = List[Int]()
        one.append(tok)
        if self.nosync:
            self.ctx.enqueue_memset(self.miss_flag_d.create_sub_buffer[i32](0, 2), 0)
        self.forward(one, 1)
        self.dn += 1
        self.rc = (self.rc + 1) % self.rw
        self.head(0, 1, Self.ia(self.vids), Self.da(self.vprob, 0))
        if self.nosync:
            self.ctx.enqueue_copy(dst_buf=self.selh.create_sub_buffer[i32](0, 2), src_buf=self.miss_flag_d.create_sub_buffer[i32](0, 2))
        self.ctx.enqueue_copy(dst_buf=self.vidh.create_sub_buffer[i32](0, 1), src_buf=self.vids.create_sub_buffer[i32](0, 1))
        self.ctx.synchronize()
        if self.nosync and self.selh[0] != 0:
            raise Error("q4x: fast path miss (Q4X_NOSYNC=1) at pos " + String(pos) + "; use bench-perfect warm or unset Q4X_NOSYNC")
        return Int(self.vidh.unsafe_ptr()[0])

    def loop_entry(mut self, p: Int) raises:
        if not self.loop_mix_on:
            return
        var pid = min(max(p, 1), 2)
        var base_slot = 6 + (pid - 1) * 10
        var T = self.T
        # ns -> loop_cat[:, 0..HCD], na -> loop_cat[:, HCD..2*HCD]
        self.ctx.enqueue_function[amar_q4x_loop_norm_rms](
            Self.da(self.loop_sprev, 0), Self.da(self.loop_f32, 1 * HCD), Self.da(self.loop_cat, 0), Self.da(self.loop_rms_ns, 0), Self.da(self.loop_mid, 0),
            Int32(HCD), Int32(2 * HCD), Int32(0),
            grid_dim=(HC, T), block_dim=256,
        )
        self.ctx.enqueue_function[amar_q4x_loop_norm_rms](
            Self.da(self.loop_anchor, 0), Self.da(self.loop_f32, 0), Self.da(self.loop_cat, 0), Self.da(self.loop_rms_a, 0), Self.da(self.loop_mid, 0),
            Int32(HCD), Int32(2 * HCD), Int32(HCD),
            grid_dim=(HC, T), block_dim=256,
        )
        var w_a = MutPointer[Scalar[bf16], MutAnyOrigin](unsafe_from_address=Int(self.loop_bf16.unsafe_ptr()))
        var w_b = MutPointer[Scalar[bf16], MutAnyOrigin](unsafe_from_address=Int(self.loop_bf16.unsafe_ptr()) + 2097152 * 2)
        self.ctx.enqueue_function[amar_q4x_loop_proj_a](
            Self.da(self.loop_cat, 0), w_a, Self.da(self.loop_mid, 0), Int32(2 * HCD), Int32(128), Int32(2 * HCD),
            grid_dim=(32, T), block_dim=128,
        )
        self.ctx.enqueue_function[amar_q4x_loop_proj_b](
            Self.da(self.loop_mid, 0), w_b, Self.da(self.loop_delta, 0), Int32(128), Int32(HCD),
            grid_dim=(HCD // 256, T), block_dim=256,
        )
        self.ctx.enqueue_function[amar_q4x_loop_blend_entry](
            Self.da(self.loop_anchor, 0), Self.da(self.loop_cat, 0), Self.da(self.loop_delta, 0),
            Self.da(self.loop_rms_a, 0), Self.da(self.loop_rms_ns, 0),
            Self.da(self.loop_f32, base_slot * HCD), Self.da(self.loop_f32, (base_slot + 1) * HCD),
            Self.da(self.rb, 0), Int32(2 * HCD),
            grid_dim=(HC, T), block_dim=256,
        )
        self.loop_calls += 1
        if self.loop_log and not self.loop_act_logged:
            self.loop_act_logged = True
            var ha = self.ctx.enqueue_create_host_buffer[f32](HC)
            var hns = self.ctx.enqueue_create_host_buffer[f32](HC)
            self.ctx.enqueue_copy(dst_buf=ha, src_buf=self.loop_rms_a.create_sub_buffer[f32](0, HC))
            self.ctx.enqueue_copy(dst_buf=hns, src_buf=self.loop_rms_ns.create_sub_buffer[f32](0, HC))
            self.ctx.synchronize()
            print("q4x: loop_act pass", p, "anchor_rms0", ha[0], "sprev_rms0", hns[0], "depth", self.loop_depth)

    def loop_mixer(mut self, p: Int, m_idx: Int) raises:
        if not self.loop_mix_on or m_idx < 0 or m_idx >= 4:
            return
        var pid = min(max(p, 1), 2)
        var base_slot = 6 + (pid - 1) * 10 + 2 + m_idx * 2
        var T = self.T
        self.ctx.enqueue_function[amar_q4x_loop_norm_rms](
            Self.da(self.loop_sprev, 0), Self.da(self.loop_f32, (2 + m_idx) * HCD), Self.da(self.loop_cat, 0), Self.da(self.loop_rms_ns, 0), Self.da(self.loop_mid, 0),
            Int32(HCD), Int32(HCD), Int32(0),
            grid_dim=(HC, T), block_dim=256,
        )
        var bf_off = (3145728 + m_idx * 2097152) * 2
        var w_a = MutPointer[Scalar[bf16], MutAnyOrigin](unsafe_from_address=Int(self.loop_bf16.unsafe_ptr()) + bf_off)
        var w_b = MutPointer[Scalar[bf16], MutAnyOrigin](unsafe_from_address=Int(self.loop_bf16.unsafe_ptr()) + bf_off + 1048576 * 2)
        self.ctx.enqueue_function[amar_q4x_loop_proj_a](
            Self.da(self.loop_cat, 0), w_a, Self.da(self.loop_mid, 0), Int32(HCD), Int32(128), Int32(HCD),
            grid_dim=(32, T), block_dim=128,
        )
        self.ctx.enqueue_function[amar_q4x_loop_proj_b](
            Self.da(self.loop_mid, 0), w_b, Self.da(self.loop_delta, 0), Int32(128), Int32(HCD),
            grid_dim=(HCD // 256, T), block_dim=256,
        )
        self.ctx.enqueue_function[amar_q4x_loop_blend_mix](
            Self.da(self.rb, 0), Self.da(self.loop_delta, 0),
            Self.da(self.loop_f32, (base_slot + 1) * HCD), Self.da(self.loop_f32, base_slot * HCD),
            Self.da(self.rb, 0),
            grid_dim=(HC, T), block_dim=256,
        )
        self.loop_calls += 1

    def run_layer(mut self, il: Int) raises:
        var pre = "blk." + String(il) + "."
        var t0 = self.tick_prof()
        self.hc_mix(pre + "hc_attn_", il)
        var t1 = self.tick_prof()
        if self.recr(il):
            self.ssm_layer(il)
        else:
            self.attn_layer(il)
        var t2 = self.tick_prof()
        self.combine()
        self.hc_mix(pre + "hc_ffn_", il)
        var t3 = self.tick_prof()
        self.ffn(il)
        self.combine()
        var t4 = self.tick_prof()
        self.prof[0] += (t1 - t0) + (t3 - t2)
        self.prof[1 if self.recr(il) else 2] += t2 - t1
        self.prof[3] += t4 - t3
        self.dd("l_last", il, self.rb, 0, HCD, HCD)

    def stage_vision(mut self, prompt: List[Int], embeds: List[String]) raises:
        self.imgmap = List[Int](length=len(prompt), fill=-1)
        self.imgrows = List[Vec]()
        var rows = 0
        var p = 0
        var i = 0
        var k = 0
        var ph = self.pos3h.unsafe_ptr()
        while len(prompt) > i:
            if prompt[i] != IMAGE_PAD:
                ph[3 * i] = Int32(p)
                ph[3 * i + 1] = Int32(p)
                ph[3 * i + 2] = Int32(p)
                p += 1
                i += 1
                continue
            var run = 0
            while len(prompt) > i + run and prompt[i + run] == IMAGE_PAD:
                run += 1
            if k >= len(embeds):
                raise Error("q4x vision: prompt has more image runs than embeds (" + String(len(embeds)) + ")")
            var buf: List[UInt8]
            with open(embeds[k], "r") as f:
                buf = f.read_bytes()
            if 20 > len(buf) or buf[0] != 66 or buf[1] != 69 or buf[2] != 77 or buf[3] != 66:
                raise Error("q4x vision: not a BEMB file: " + embeds[k])
            var n_tok = le32(buf, 8)
            var n_embd = le32(buf, 12)
            var n_pos = le32(buf, 16)
            if n_embd != H:
                raise Error("q4x vision: embeds width " + String(n_embd) + " != H " + String(H) + ": " + embeds[k])
            if n_tok != run:
                raise Error("q4x vision: image " + String(k) + " has " + String(n_tok) + " tokens but the prompt run has " + String(run))
            if rows + n_tok > IMG_CAP:
                raise Error("q4x vision: image tokens exceed IMG_CAP " + String(IMG_CAP))
            var hdr = 20 + 12 * n_tok
            if len(buf) != hdr + 4 * n_tok * H:
                raise Error("q4x vision: embeds file size mismatch: " + embeds[k])
            var fp = UnsafePointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(buf.unsafe_ptr())).unsafe_offset(hdr).unsafe_bitcast[Float32]()
            for j in range(n_tok):
                var t = le32(buf, 20 + 12 * j)
                var x = le32(buf, 24 + 12 * j)
                var y = le32(buf, 28 + 12 * j)
                ph[3 * (i + j)] = Int32(p + t)
                ph[3 * (i + j) + 1] = Int32(p + y)
                ph[3 * (i + j) + 2] = Int32(p + x)
                self.imgmap[i + j] = rows + j
                var row = zeros(H)
                for c in range(H):
                    row[c] = fp[unsafe_offset=j * H + c]
                self.imgrows.append(row^)
            rows += n_tok
            p += n_pos
            i += run
            k += 1
        if k != len(embeds):
            raise Error("q4x vision: embeds has " + String(len(embeds)) + " files but the prompt has " + String(k) + " image runs")
        var p_end = p
        while self.kvmax > i:
            ph[3 * i] = Int32(p)
            ph[3 * i + 1] = Int32(p)
            ph[3 * i + 2] = Int32(p)
            p += 1
            i += 1
        self.ctx.enqueue_copy(dst_buf=self.pos3d.create_sub_buffer[i32](0, 3 * self.kvmax), src_buf=self.pos3h.create_sub_buffer[i32](0, 3 * self.kvmax))
        self.ctx.synchronize()
        var adapter_dir = getenv("BARO_SEMANTIC_ADAPTER_DIR", "")
        if adapter_dir != "" and rows > 0:
            var adapter = LatentMLPAdapter(adapter_dir, H, 256, H)
            var scratch_rank = List[Float32](unsafe_uninit_length=256)
            for r in range(rows):
                adapter.forward_in_place(self.imgrows[r], scratch_rank)
            print("vision: applied semantic latent MLP adapter (rank 256) in-place on", rows, "image rows")
        self.vis_on = True
        print("vision: images", len(embeds), " image tokens", rows, " text positions end at", p_end, " mrope on, spec off, prefix checkpoints off")

    def step_vec(mut self, tok: Int, v: Vec) raises -> Vec:
        if len(v) != H:
            raise Error("q4x: input vector of " + String(len(v)) + " values, need " + String(H))
        self.vin = v.copy()
        var lg = self.step(tok)
        self.vin = Vec()
        return lg^

    def soft_vec(mut self, lg: Vec, k: Int, norm: Float32) raises -> Vec:
        var cb = min(self.cap, YMAX // H)
        if cb < 1:
            raise Error("q4x: soft step needs a batch cap >= 1")
        var mx = lg[0]
        for i in range(VOCAB):
            mx = max(mx, lg[i])
        var cand = List[Int]()
        var cut = mx - 30.0
        while len(cand) < k:
            cand = List[Int]()
            for i in range(VOCAB):
                if lg[i] > cut:
                    cand.append(i)
            cut -= 30.0
        var keys = List[Int]()
        for i in cand:
            var b = Int(bitcast[DType.uint32](lg[i]))
            var ob = b ^ 0xFFFFFFFF if b >= 0x80000000 else b | 0x80000000
            keys.append(((0xFFFFFFFF - ob) << 32) | i)
        sort(keys)
        var top = List[Int]()
        for j in range(k):
            top.append(keys[j] & 0xFFFFFFFF)
        var w = List[Float64]()
        var z = 0.0
        for j in range(k):
            w.append(exp(Float64(lg[top[j]] - lg[top[0]])))
            z += w[j]
        var acc = List[Float64](length=H, fill=0.0)
        var ih = self.idsh.unsafe_ptr()
        var t0 = self.T
        var j0 = 0
        while j0 < k:
            var n = min(cb, k - j0)
            for j in range(n):
                ih[j] = Int32(top[j0 + j])
            self.ctx.enqueue_copy(dst_buf=self.idsd.create_sub_buffer[i32](0, n), src_buf=self.idsh.create_sub_buffer[i32](0, n))
            self.T = n
            self.embed_rows(Self.ia(self.idsd))
            for j in range(n):
                self.ctx.enqueue_copy(dst_buf=self.yh.create_sub_buffer[f32](j * H, H), src_buf=self.yb.create_sub_buffer[f32](j * YW, H))
            self.ctx.synchronize()
            var y = FPtr(unsafe_from_address=Int(self.yh.unsafe_ptr()))
            for j in range(n):
                var wj = w[j0 + j] / z
                for i in range(H):
                    acc[i] += wj * Float64(y[j * H + i])
            j0 += n
        self.T = t0
        var v = zeros(H)
        var ss = 0.0
        for i in range(H):
            v[i] = Float32(acc[i])
            ss += acc[i] * acc[i]
        var sc = Float32(Float64(norm) / sqrt(ss)) if norm > 0 else 1.0
        for i in range(H):
            v[i] *= sc
        return v^

    def prefill(mut self, ids: List[Int], seqlen: Int) raises -> Vec:
        if len(self.toks) != 0:
            raise Error("q4x: prefill needs a fresh engine")
        if seqlen < 1:
            raise Error("q4x: Q4X_SEQ must be >= 1")
        if len(ids) > self.kvmax:
            raise Error("q4x: prompt of " + String(len(ids)) + " tokens exceeds Q4X_TMAX " + String(self.kvmax))
        if seqlen < len(ids):
            self.toks = ids.copy()
            self.kv0 = 0
            self.forward(ids, seqlen)
            return Vec()
        var c0 = 0
        while c0 < len(ids):
            var n = min(self.cap, len(ids) - c0)
            var part = List[Int](capacity=n)
            for i in range(c0, c0 + n):
                part.append(ids[i])
            self.toks.extend(part.copy())
            self.kv0 = c0
            self.forward(part, n)
            self.rc = (self.rc + n) % self.rw
            c0 += n
        return self.logits()

    def snap_clear(mut self):
        for i in range(len(self.snap_pos)):
            self.snap_pos[i] = -1

    def snap_take(mut self, pos: Int) raises:
        # Copy the recurrent state (valid after exactly `pos` tokens) to host RAM.
        var slot = -1
        for i in range(len(self.snap_pos)):
            if self.snap_pos[i] == pos:
                slot = i
                break
        if slot < 0:
            for i in range(len(self.snap_pos)):
                if self.snap_pos[i] < 0:
                    slot = i
                    break
        if slot < 0 and len(self.snap_pos) < MEM_SNAPS:
            self.snap_pos.append(-1)
            self.snap_rc.append(0)
            self.snap_h.append(self.ctx.enqueue_create_host_buffer[f32](self.hn))
            self.snap_c.append(self.ctx.enqueue_create_host_buffer[f32](self.cn))
            self.snap_s.append(self.ctx.enqueue_create_host_buffer[f32](self.sn_))
            slot = len(self.snap_pos) - 1
        if slot < 0:
            # Full: evict the lowest position that this request does not want (first hint, stops).
            var ev = -1
            for i in range(len(self.snap_pos)):
                var prot = False
                for q in self.snap_keep:
                    if q == self.snap_pos[i]:
                        prot = True
                if not prot and (ev < 0 or self.snap_pos[i] < self.snap_pos[ev]):
                    ev = i
            if ev < 0:
                ev = 0
                for i in range(len(self.snap_pos)):
                    if self.snap_pos[i] < self.snap_pos[ev]:
                        ev = i
            slot = ev
        self.ctx.synchronize()
        self.ctx.enqueue_copy(dst_buf=self.snap_h[slot], src_buf=self.histd)
        self.ctx.enqueue_copy(dst_buf=self.snap_c[slot], src_buf=self.convd)
        self.ctx.enqueue_copy(dst_buf=self.snap_s[slot], src_buf=self.sd)
        self.ctx.synchronize()
        self.snap_pos[slot] = pos
        self.snap_rc[slot] = self.rc

    def save_mem(mut self, prompt: List[Int]) raises:
        # Snapshots were taken during prefill; record which tokens they belong to.
        self.mem_ok = True
        self.mem_toks = prompt.copy()
        self.mem_kv0 = len(prompt)
        self.mem_rc = self.rc
        var ns = 0
        for i in range(len(self.snap_pos)):
            if self.snap_pos[i] >= 0:
                ns += 1
        print("q4x: mem state saved tokens", len(prompt), "snapshots", ns)

    def try_restore_full(mut self, prompt: List[Int], mut lg: Vec) raises -> Bool:
        if not self.full_mem_on or len(prompt) == 0 or len(prompt) > 2048:
            return False
        for si in range(len(self.full_slots)):
            if len(self.full_slots[si].toks) != len(prompt):
                continue
            var matched = True
            for j in range(len(prompt)):
                if self.full_slots[si].toks[j] != prompt[j]:
                    matched = False
                    break
            if not matched:
                continue
            var lp = len(prompt)
            self.toks = prompt.copy()
            self.kv0 = lp
            self.rc = lp % self.rw
            self.T = 1
            self.S = 1
            var cp = self.full_stage_c.unsafe_ptr()
            for j in range(len(self.full_slots[si].convs)):
                cp[j] = self.full_slots[si].convs[j]
            var sp = self.full_stage_s.unsafe_ptr()
            for j in range(len(self.full_slots[si].sds)):
                sp[j] = self.full_slots[si].sds[j]
            var hp = self.full_stage_h.unsafe_ptr()
            for j in range(len(self.full_slots[si].hists)):
                hp[j] = self.full_slots[si].hists[j]
            self.ctx.enqueue_copy(dst_buf=self.convd, src_buf=self.full_stage_c)
            self.ctx.enqueue_copy(dst_buf=self.sd, src_buf=self.full_stage_s)
            self.ctx.enqueue_copy(dst_buf=self.histd, src_buf=self.full_stage_h)
            var row_elems = lp * NKV * HD
            var stp = self.kv_stage.unsafe_ptr()
            for ia in range(NATT):
                var base = ia * row_elems
                for j in range(row_elems):
                    stp[j] = self.full_slots[si].k[base + j]
                self.ctx.enqueue_copy(
                    dst_buf=self.kcd.create_sub_buffer[f32](ia * self.kvmax * NKV * HD, row_elems),
                    src_buf=self.kv_stage.create_sub_buffer[f32](0, row_elems),
                )
                self.ctx.synchronize()
                for j in range(row_elems):
                    stp[j] = self.full_slots[si].v[base + j]
                self.ctx.enqueue_copy(
                    dst_buf=self.vcd.create_sub_buffer[f32](ia * self.kvmax * NKV * HD, row_elems),
                    src_buf=self.kv_stage.create_sub_buffer[f32](0, row_elems),
                )
                self.ctx.synchronize()
            lg = self.full_slots[si].lg.copy()
            return True
        return False

    def save_full(mut self, prompt: List[Int], lg: Vec) raises:
        if not self.full_mem_on or len(prompt) == 0 or len(prompt) > 2048 or len(lg) != VOCAB:
            return
        for si in range(len(self.full_slots)):
            if len(self.full_slots[si].toks) == len(prompt):
                var same = True
                for j in range(len(prompt)):
                    if self.full_slots[si].toks[j] != prompt[j]:
                        same = False
                        break
                if same:
                    return
        var slot = FullPromptSlot()
        slot.toks = prompt.copy()
        var nc = self.full_ngdn * self.rw * 3 * CONV_CH
        var ns = self.full_ngdn * self.rw * SV * SD * SD
        var nh = self.rw * PLE_HIST * HCD
        self.ctx.enqueue_copy(dst_buf=self.full_stage_c, src_buf=self.convd)
        self.ctx.enqueue_copy(dst_buf=self.full_stage_s, src_buf=self.sd)
        self.ctx.enqueue_copy(dst_buf=self.full_stage_h, src_buf=self.histd)
        self.ctx.synchronize()
        slot.convs = List[Float32](length=nc, fill=Float32(0))
        slot.sds = List[Float32](length=ns, fill=Float32(0))
        slot.hists = List[Float32](length=nh, fill=Float32(0))
        var cp = self.full_stage_c.unsafe_ptr()
        for j in range(nc):
            slot.convs[j] = cp[j]
        var sp = self.full_stage_s.unsafe_ptr()
        for j in range(ns):
            slot.sds[j] = sp[j]
        var hp = self.full_stage_h.unsafe_ptr()
        for j in range(nh):
            slot.hists[j] = hp[j]
        var lp = len(prompt)
        var row_elems = lp * NKV * HD
        slot.k = List[Float32](length=NATT * row_elems, fill=Float32(0))
        slot.v = List[Float32](length=NATT * row_elems, fill=Float32(0))
        var stp = self.kv_stage.unsafe_ptr()
        for ia in range(NATT):
            self.ctx.enqueue_copy(
                dst_buf=self.kv_stage.create_sub_buffer[f32](0, row_elems),
                src_buf=self.kcd.create_sub_buffer[f32](ia * self.kvmax * NKV * HD, row_elems),
            )
            self.ctx.synchronize()
            var base = ia * row_elems
            for j in range(row_elems):
                slot.k[base + j] = stp[j]
            self.ctx.enqueue_copy(
                dst_buf=self.kv_stage.create_sub_buffer[f32](0, row_elems),
                src_buf=self.vcd.create_sub_buffer[f32](ia * self.kvmax * NKV * HD, row_elems),
            )
            self.ctx.synchronize()
            for j in range(row_elems):
                slot.v[base + j] = stp[j]
        slot.lg = lg.copy()
        if len(self.full_slots) >= 8:
            _ = self.full_slots.pop(0)
        self.full_slots.append(slot^)
        self.full_dirty = True

    def save_full_ckpt(mut self, path: String) raises:
        var nc = self.full_ngdn * self.rw * 3 * CONV_CH
        var ns = self.full_ngdn * self.rw * SV * SD * SD
        var nh = self.rw * PLE_HIST * HCD
        var tmp = path + ".tmp"
        var f = open(tmp, "w")
        var hdr = List[Int64](length=7, fill=0)
        hdr[0] = Int64(0x51345843)
        hdr[1] = Int64(1)
        hdr[2] = Int64(self.full_ngdn)
        hdr[3] = Int64(NATT)
        hdr[4] = Int64(self.rw)
        hdr[5] = Int64(VOCAB)
        hdr[6] = Int64(len(self.full_slots))
        f.write_bytes(Span[UInt8](unsafe_ptr=hdr.unsafe_ptr().bitcast[UInt8](), length=7 * 8))
        for si in range(len(self.full_slots)):
            var lp = len(self.full_slots[si].toks)
            var tlen = List[Int64](length=1, fill=Int64(lp))
            f.write_bytes(Span[UInt8](unsafe_ptr=tlen.unsafe_ptr().bitcast[UInt8](), length=8))
            var t64 = List[Int64](length=lp, fill=0)
            for j in range(lp):
                t64[j] = Int64(self.full_slots[si].toks[j])
            f.write_bytes(Span[UInt8](unsafe_ptr=t64.unsafe_ptr().bitcast[UInt8](), length=lp * 8))
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].convs.unsafe_ptr().bitcast[UInt8](), length=nc * 4))
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].sds.unsafe_ptr().bitcast[UInt8](), length=ns * 4))
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].hists.unsafe_ptr().bitcast[UInt8](), length=nh * 4))
            var klen = NATT * lp * NKV * HD
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].k.unsafe_ptr().bitcast[UInt8](), length=klen * 4))
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].v.unsafe_ptr().bitcast[UInt8](), length=klen * 4))
            f.write_bytes(Span[UInt8](unsafe_ptr=self.full_slots[si].lg.unsafe_ptr().bitcast[UInt8](), length=VOCAB * 4))
        f.close()
        var tmp_z = tmp + "\0"
        var dst_z = path + "\0"
        _ = external_call["rename", Int32](tmp_z.as_bytes().unsafe_ptr(), dst_z.as_bytes().unsafe_ptr())
        self.full_dirty = False
        print("q4x: saved full ckpt", len(self.full_slots), "slots ->", path)

    def load_full_ckpt(mut self, path: String) raises:
        if not exists(path):
            return
        var f = open(path, "r")
        var raw = f.read_bytes()
        f.close()
        if len(raw) < 7 * 8:
            return
        var p = raw.unsafe_ptr()
        var hdr = p.bitcast[Int64]()
        if hdr[0] != Int64(0x51345843) or hdr[1] != Int64(1) or Int(hdr[2]) != self.full_ngdn or Int(hdr[3]) != NATT or Int(hdr[4]) != self.rw or Int(hdr[5]) != VOCAB:
            print("q4x: ignoring stale full ckpt", path)
            return
        var count = Int(hdr[6])
        var off = 7 * 8
        var nc = self.full_ngdn * self.rw * 3 * CONV_CH
        var ns = self.full_ngdn * self.rw * SV * SD * SD
        var nh = self.rw * PLE_HIST * HCD
        for _ in range(count):
            if off + 8 > len(raw):
                break
            var lp = Int((p + off).bitcast[Int64]()[0])
            off += 8
            var klen = NATT * lp * NKV * HD
            var need = lp * 8 + (nc + ns + nh + 2 * klen + VOCAB) * 4
            if lp <= 0 or lp > 2048 or off + need > len(raw):
                break
            var slot = FullPromptSlot()
            slot.toks = List[Int](capacity=lp)
            var tp = (p + off).bitcast[Int64]()
            for j in range(lp):
                slot.toks.append(Int(tp[j]))
            off += lp * 8
            slot.convs = List[Float32](length=nc, fill=Float32(0))
            var fp = (p + off).bitcast[Float32]()
            for j in range(nc):
                slot.convs[j] = fp[j]
            off += nc * 4
            slot.sds = List[Float32](length=ns, fill=Float32(0))
            fp = (p + off).bitcast[Float32]()
            for j in range(ns):
                slot.sds[j] = fp[j]
            off += ns * 4
            slot.hists = List[Float32](length=nh, fill=Float32(0))
            fp = (p + off).bitcast[Float32]()
            for j in range(nh):
                slot.hists[j] = fp[j]
            off += nh * 4
            slot.k = List[Float32](length=klen, fill=Float32(0))
            fp = (p + off).bitcast[Float32]()
            for j in range(klen):
                slot.k[j] = fp[j]
            off += klen * 4
            slot.v = List[Float32](length=klen, fill=Float32(0))
            fp = (p + off).bitcast[Float32]()
            for j in range(klen):
                slot.v[j] = fp[j]
            off += klen * 4
            slot.lg = List[Float32](length=VOCAB, fill=Float32(0))
            fp = (p + off).bitcast[Float32]()
            for j in range(VOCAB):
                slot.lg[j] = fp[j]
            off += VOCAB * 4
            self.full_slots.append(slot^)
        print("q4x: loaded full ckpt", len(self.full_slots), "slots <-", path)

    def try_restore_mem(mut self, prompt: List[Int]) raises -> Int:
        # Returns number of prompt tokens already covered (restored KV + recurrent snapshot).
        if not self.mem_ok:
            return 0
        var n = min(len(self.mem_toks), len(prompt))
        var i = 0
        while i < n:
            if self.mem_toks[i] != prompt[i]:
                break
            i += 1
        # Snapshots past the common prefix describe other tokens: drop them.
        var best = -1
        for k in range(len(self.snap_pos)):
            if self.snap_pos[k] > i:
                self.snap_pos[k] = -1
            elif self.snap_pos[k] > 0 and self.snap_pos[k] <= len(prompt) - 1 and (best < 0 or self.snap_pos[k] > self.snap_pos[best]):
                best = k
        print("q4x: mem common prefix", i, "of", len(prompt), "snapshot", self.snap_pos[best] if best >= 0 else 0)
        if best < 0:
            return 0
        var p = self.snap_pos[best]
        self.ctx.enqueue_copy(dst_buf=self.histd, src_buf=self.snap_h[best])
        self.ctx.enqueue_copy(dst_buf=self.convd, src_buf=self.snap_c[best])
        self.ctx.enqueue_copy(dst_buf=self.sd, src_buf=self.snap_s[best])
        self.ctx.synchronize()
        self.toks = List[Int](capacity=p)
        for j in range(p):
            self.toks.append(prompt[j])
        self.kv0 = p
        self.rc = self.snap_rc[best]
        self.T = 0
        self.S = 1
        return p

    def prefill_mem(mut self, prompt: List[Int], start: Int, hints: List[Int]) raises -> Vec:
        # Prefill prompt[start:] (engine already holds the state after `start` tokens),
        # snapshotting the recurrent state at chosen positions and at the prompt end.
        var stops = List[Int]()
        var nh = len(hints)
        for k in range(nh):
            var c = hints[k]
            if c > start and c < len(prompt) and (k == 0 or k >= nh - 5):
                if len(stops) == 0 or c > stops[len(stops) - 1]:
                    stops.append(c)
        stops.append(len(prompt))
        self.snap_keep = stops.copy()
        if nh > 0:
            self.snap_keep.append(hints[0])
        var c0 = start
        var si = 0
        while c0 < len(prompt):
            while stops[si] <= c0:
                si += 1
            var n = min(self.cap, stops[si] - c0)
            var part = List[Int](capacity=n)
            for i in range(c0, c0 + n):
                part.append(prompt[i])
            self.toks.extend(part.copy())
            self.kv0 = c0
            self.forward(part, n)
            self.rc = (self.rc + n) % self.rw
            c0 += n
            if c0 == stops[si]:
                self.snap_take(c0)
        return self.logits()

    def reset(mut self, keep_mem: Bool = False) raises:
        if not keep_mem:
            self.mem_ok = False
            self.mem_toks = List[Int]()
        self.toks = List[Int]()
        self.kv0 = 0
        self.rc = 0
        self.vin = Vec()
        self.vis_on = False
        self.imgmap = List[Int]()
        self.imgrows = List[Vec]()
        self.misses = 0
        self.ebytes = 0
        self.cpun = 0
        for i in range(len(self.pc)):
            self.pc[i] = 0
        comptime if LOGDE:
            for i in range(len(self.dov_s)):
                self.dov_s[i] = 0
            for e in range(NE):
                self.dov_d[e] = 0
                self.dov_p[e] = 0
        self.dc = Dict[String, Int]()
        self.dn = 0
        for i in range(len(self.prof)):
            self.prof[i] = 0
        # Recurrent state is latest-only: always start clean (a snapshot is copied back after).
        self.histd.enqueue_fill(0)
        self.convd.enqueue_fill(0)
        self.sd.enqueue_fill(0)
        if not keep_mem:
            self.snap_clear()
        for ai in range(NATT):
            self.ikr[ai] = Vec()
            self.ipool[ai] = Vec()

    def head(mut self, r0: Int, n: Int, ids: IPtr, prob: FPtr, nv: Int = VOCAB) raises:
        var r = self.ix["output.weight"]
        var X = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        var wa = Int(self.wd.unsafe_ptr()) + self.woff["output.weight"]
        var rowb = ggml_row_bytes(r.gtype, r.dims[0])
        if n > 1:
            if r0 != 0:
                raise Error("q4x: multi-row head starts at row 0")
            self.gemm(X, r.gtype, wa, Int(self.ztab.unsafe_ptr()), Int(self.vtd.unsafe_ptr()) + 4 * self.v4off[n - 1], (n + PF_R - 1) // PF_R, 0, 0, Int(self.lgd.unsafe_ptr()), VOCAB, r.dims[0], nv, nv, rowb)
        else:
            self.launch[1](X, r.gtype, wa, Int(self.ztab.unsafe_ptr()), Int(self.vtd.unsafe_ptr()) + 16 * r0, 1, 0, 0, Int(self.lgd.unsafe_ptr()), VOCAB, r.dims[0], nv, nv, rowb)
        self.ctx.enqueue_function[amar_q4x_argmax_p](Self.da(self.lgd, r0 * VOCAB), Int32(VOCAB), Int32(nv), Int32(AM_NB), Self.da(self.amp, 0), grid_dim=(AM_NB, n), block_dim=256)
        self.ctx.enqueue_function[amar_q4x_argmax_r](Self.da(self.amp, 0), Int32(AM_NB), Int32(nv), ids, prob, grid_dim=n, block_dim=256)

    def verify(mut self, win: List[Int]) raises -> List[Int]:
        var pos = len(self.toks)
        if pos + len(win) > self.kvmax:
            raise Error("q4x: verify window past Q4X_TMAX " + String(self.kvmax))
        for t in win:
            self.toks.append(t)
        self.kv0 = pos
        self.mverify = self.mtron
        comptime if LOGDE:
            self.dov_v = self.dov_live
        self.forward(win, len(win))
        comptime if LOGDE:
            if self.dov_v:
                self.dov_s[NL * DOV_W] += 1
                for e in range(NE):
                    self.dov_s[NL * DOV_W + 1] += self.dov_d[e]
                    self.dov_s[NL * DOV_W + 2] += self.dov_p[e]
            self.dov_v = False
            self.dov_live = False
        self.mverify = False
        self.head(0, len(win), Self.ia(self.vids), Self.da(self.vprob, 0))
        self.ctx.enqueue_copy(dst_buf=self.vidh.create_sub_buffer[i32](0, len(win)), src_buf=self.vids.create_sub_buffer[i32](0, len(win)))
        self.ctx.synchronize()
        var a = List[Int]()
        for i in range(len(win)):
            a.append(Int(self.vidh.unsafe_ptr()[i]))
        return a^

    def accept(mut self, n: Int):
        var keep = len(self.toks) - self.T + n
        while len(self.toks) > keep:
            _ = self.toks.pop()
        self.rc = (self.rc + n) % self.rw

    def mtp_ffn(mut self) raises:
        var p = "blk." + String(MTP_L) + "."
        var T = self.T
        var G = T * TOPK
        var cur = Self.da(self.curb, 0)
        self.fmv(p + "ffn_gate_inp.weight", cur, H, Self.da(self.yb, 0), YW, p + "ffn_gate_inp_shexp.weight")
        self.seq += 1
        self.ctx.enqueue_function[amar_q4x_router[NE]](Self.da(self.yb, 0), Int32(YW), Self.ia(self.selb), Self.da(self.wtsb, 0), self.seq, Int32(TOPK), Self.da(self.kbias, 0), Int32(0), grid_dim=T, block_dim=NE)
        comptime if LOGDE:
            self.ctx.enqueue_copy(dst_buf=self.selh.create_sub_buffer[i32](0, T * Q4X_SEL), src_buf=self.selb.create_sub_buffer[i32](0, T * Q4X_SEL))
            self.ctx.synchronize()
            var dsp = IPtr(unsafe_from_address=Int(self.selh.unsafe_ptr()))
            for t in range(T):
                for j in range(TOPK):
                    self.dov_d[Int(dsp[unsafe_offset=t * Q4X_SEL + 1 + j])] = 1
        if self.mtron:
            self.ctx.enqueue_copy(dst_buf=self.selh.create_sub_buffer[i32](0, T * Q4X_SEL), src_buf=self.selb.create_sub_buffer[i32](0, T * Q4X_SEL))
            self.ctx.synchronize()
            var sp = IPtr(unsafe_from_address=Int(self.selh.unsafe_ptr()) + (T - 1) * Q4X_SEL * 4 + 4)
            var line = "D " + String(self.mtround) + " " + String(self.mstep)
            for j in range(TOPK):
                line += " " + String(Int(sp[unsafe_offset=j]))
            self.mtr.write(line + "\n")
            self.mstep += 1
        self.ctx.enqueue_function[amar_q4x_mtp_tab](Self.ia(self.selb), LPtr(unsafe_from_address=Int(self.mtab.unsafe_ptr())), Int32(T), Int32(TOPK), Int32(NE), Int64(self.mgs), Int64(self.mgs), Int64(self.mds), Int64(NE * self.mgs), Int64(2 * NE * self.mgs), grid_dim=(G + 63) // 64, block_dim=64)
        var ec = Int(self.mexp.unsafe_ptr())
        var td = Int(self.mtab.unsafe_ptr())
        var tiles = Int(self.mtiles.unsafe_ptr())
        var Xc = TileTensor(self.xcur, row_major(self.cap, Idx[H]))
        self.gemm(Xc, 2, ec, td, tiles, G, Int(self.mxmap.unsafe_ptr()), 0, Int(self.yeu.unsafe_ptr()), 2 * FF, H, 2 * FF, FF, (H // 32) * Q4_BYTES)
        var sgn = p + "ffn_gate_shexp.weight"
        var sun = p + "ffn_up_shexp.weight"
        if T <= 4 and not self.nofuse and self.ix[sgn].gtype == 8 and self.ix[sun].gtype == 8 and sgn not in self.fskip and sun not in self.fskip:
            if T == 1:
                self.shexp_gu_q80[1](Xc, sgn, sun)
            elif T == 2:
                self.shexp_gu_q80[2](Xc, sgn, sun)
            elif T == 3:
                self.shexp_gu_q80[3](Xc, sgn, sun)
            else:
                self.shexp_gu_q80[4](Xc, sgn, sun)
        else:
            _ = self.gemv(sgn, Xc, Self.da(self.yb, Y_SG), YW)
            _ = self.gemv(sun, Xc, Self.da(self.yb, Y_SU), YW)
        self.ctx.enqueue_function[amar_q4x_swiglu](Self.da(self.yeu, 0), Self.ha(self.xexp), Int32(FF), Int32(G * FF), Self.da(self.yb, Y_SG), Self.da(self.yb, Y_SU), Int32(YW), Self.ha(self.xsh), Int32(FF), Int32(T * FF), Int32(FF), grid_dim=(G * FF + T * FF + 255) // 256, block_dim=256)
        self.gemm(TileTensor(self.xexp, row_major(self.cap * TOPK, Idx[FF])), 2, ec, td + 8 * 2 * NE, tiles, G, 0, Int(self.mymap.unsafe_ptr()), Int(self.ydn.unsafe_ptr()), H, FF, H, H, (FF // 32) * Q4_BYTES)
        _ = self.gemv(p + "ffn_down_shexp.weight", TileTensor(self.xsh, row_major(self.cap, Idx[FF])), Self.da(self.yb, Y_SD), YW)
        self.ctx.enqueue_function[amar_q4x_ffn_out](Self.da(self.ydn, 0), Self.da(self.wtsb, 0), Self.da(self.yb, Y_SD), Int32(YW), Self.da(self.yb, NE), Int32(YW), cur, Int32(TOPK), grid_dim=(H // 256, T), block_dim=256)

    def mtp_pass(mut self, n: Int, idp: IPtr, pos0: Int) raises:
        var p = "blk." + String(MTP_L) + "."
        if n > self.mcap:
            raise Error("q4x: MTP pass of " + String(n) + " rows, tables hold Q4X_SPEC + 1 = " + String(self.mcap))
        if pos0 + n > self.kvmax:
            raise Error("q4x: MTP position past Q4X_TMAX " + String(self.kvmax))
        self.T = n
        self.S = 1
        self.set_rows(n, n)
        self.embed_rows(idp)
        self.ctx.enqueue_function[amar_q4x_mtp_in](Self.da(self.yb, 0), Int32(YW), self.fp(p + "nextn.enorm.weight"), Self.da(self.rb, 0), self.fp(p + "nextn.hnorm.weight"), Self.ha(self.xeh), grid_dim=(HC, n), block_dim=256)
        var nt = (n * HC + PF_R - 1) // PF_R
        var r = self.ix[p + "nextn.eh_proj.weight"]
        self.launch[PF_R](TileTensor(self.xeh, row_major(self.mcap * HC, Idx[2 * H])), r.gtype, Int(self.wd.unsafe_ptr()) + self.woff[p + "nextn.eh_proj.weight"], Int(self.ztab.unsafe_ptr()), Int(self.ehtd.unsafe_ptr()) + 4 * self.ehoff[n - 1], nt, 0, 0, Int(self.rb.unsafe_ptr()), H, 2 * H, H, H, ggml_row_bytes(r.gtype, 2 * H))
        self.pending = False
        var kv = self.kv0
        self.kv0 = pos0
        self.hc_mix(p + "hc_attn_", MTP_L)
        self.attn_layer(MTP_L)
        self.combine()
        self.hc_mix(p + "hc_ffn_", MTP_L)
        self.mtp_ffn()
        self.combine()
        self.hc_mix(p + "nextn.hc_head_", -1)
        self.kv0 = kv

    def draft(mut self, ids: List[Int], pos0: Int, k: Int, pmin: Float32 = 0) raises -> Int:
        var n = len(ids)
        comptime if LOGDE:
            self.dov_p = self.dov_d.copy()
            for e in range(NE):
                self.dov_d[e] = 0
        if self.mtron:
            self.mtround += 1
            self.mstep = 0
        var ih = self.idsh.unsafe_ptr()
        for t in range(n):
            ih[t] = Int32(ids[t])
        self.ctx.enqueue_copy(dst_buf=self.idsd.create_sub_buffer[i32](0, n), src_buf=self.idsh.create_sub_buffer[i32](0, n))
        var dp = IPtr(unsafe_from_address=Int(self.vids.unsafe_ptr()) + 4 * self.mcap)
        var pp = FPtr(unsafe_from_address=Int(self.vprob.unsafe_ptr()) + 4 * self.mcap)
        self.mtp_pass(n, Self.ia(self.idsd), pos0)
        self.head(n - 1, 1, dp, pp, self.dvoc)
        if n > 1:
            self.ctx.enqueue_copy(dst_buf=self.rb.create_sub_buffer[f32](0, HCD), src_buf=self.rb.create_sub_buffer[f32]((n - 1) * HCD, HCD))
        var nd = k
        if k > 1 and pmin > 0:
            self.ctx.enqueue_copy(dst_buf=self.vprh.create_sub_buffer[f32](0, 1), src_buf=self.vprob.create_sub_buffer[f32](self.mcap, 1))
            self.ctx.synchronize()
            if self.vprh.unsafe_ptr()[0] < pmin:
                self.ctx.enqueue_copy(dst_buf=self.vidh.create_sub_buffer[i32](0, 1), src_buf=self.vids.create_sub_buffer[i32](self.mcap, 1))
                self.ctx.synchronize()
                nd = 1
        if nd == k:
            for i in range(1, k):
                self.mtp_pass(1, IPtr(unsafe_from_address=Int(dp) + 4 * (i - 1)), pos0 + n - 1 + i)
                self.head(0, 1, IPtr(unsafe_from_address=Int(dp) + 4 * i), FPtr(unsafe_from_address=Int(pp) + 4 * i), self.dvoc)
                if i + 1 < k and pmin > 0:
                    self.ctx.enqueue_copy(dst_buf=self.vprh.create_sub_buffer[f32](i, 1), src_buf=self.vprob.create_sub_buffer[f32](self.mcap + i, 1))
                    self.ctx.synchronize()
                    if self.vprh.unsafe_ptr()[i] < pmin:
                        nd = i + 1
                        break
            self.ctx.enqueue_copy(dst_buf=self.vidh.create_sub_buffer[i32](0, nd), src_buf=self.vids.create_sub_buffer[i32](self.mcap, nd))
            self.ctx.enqueue_copy(dst_buf=self.vprh.create_sub_buffer[f32](0, nd), src_buf=self.vprob.create_sub_buffer[f32](self.mcap, nd))
            self.ctx.synchronize()
        comptime if LOGDE:
            self.dov_live = True
        return nd


def le32(b: List[UInt8], o: Int) -> Int:
    return Int(b[o]) | (Int(b[o + 1]) * 256) | (Int(b[o + 2]) * 65536) | (Int(b[o + 3]) * 16777216)


def parse_embeds(line: String, mut embeds: List[String]) -> String:
    var i = json_key(line, "embeds")
    if 0 > i:
        return ""
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 91:
        return "embeds must be an array of file paths"
    i += 1
    while True:
        while len(b) > i and (b[i] == 32 or b[i] == 44):
            i += 1
        if i >= len(b):
            return "unterminated embeds array"
        if b[i] == 93:
            break
        var path = String("")
        if not json_str(line, i, path):
            return "embeds must be an array of file paths"
        i += 1
        embeds.append(path)
    return ""


def argmax(x: Vec) -> Int:
    var b = 0
    for i in range(len(x)):
        if x[i] > x[b]:
            b = i
    return b


def prompt_error(prompt: List[Int], ngen: Int, kvmax: Int) -> String:
    if len(prompt) == 0:
        return "empty prompt"
    if ngen < 0:
        return "n must be >= 0"
    if len(prompt) > kvmax or max(ngen - 1, 0) > kvmax - len(prompt):
        return "prompt+n exceeds tmax " + String(kvmax)
    for tok in prompt:
        if tok < 0 or tok >= VOCAB:
            return "prompt token outside the vocabulary"
    return ""


def main() raises:
    var a = argv()
    var serve = getenv("BARO_SERVE", "") == "1"
    if not serve and (len(a) < 2 or (not env_on("Q4X_STDIN") and len(a) < 3)):
        raise Error("q4x: expected FIRST_SHARD N_GEN TOK...")
    var pack = getenv("BARO_PACK", "") if serve else String(a[1])
    var eng = Q4X(pack)
    var force = List[Int]()
    var fs = getenv("Q4X_FORCE", "")
    if fs != "":
        for t in fs.split(","):
            var tok = Int(t)
            if tok < 0 or tok >= VOCAB:
                raise Error("q4x: Q4X_FORCE token outside the vocabulary")
            force.append(tok)
    var nostop = List[List[Int]]()
    var nostr = List[String]()
    if serve:
        var kvq_word = "f32" if eng.kvq == 0 else "bf16" if eng.kvq == 1 else "kbf16" if eng.kvq == 2 else "vbf16"
        print("{\"ready\":true,\"tmax\":" + String(eng.kvmax) + ",\"mrows\":" + String(eng.cap if eng.pf else 1) + ",\"kmax\":0,\"spec_k\":" + String(eng.spec) + ",\"loop\":" + String(1 if eng.loop_mix_on else 0) + ",\"loop_depth\":" + String(eng.loop_depth) + ",\"prefill\":" + String(1 if eng.pf else 0) + ",\"kv_quant\":\"" + kvq_word + "\",\"warm\":\"" + eng.warm_path + "\",\"pack\":\"" + pack + "\"}")
        var pending = List[String]()
        while True:
            var line = Optional[String](pending.pop(0)) if len(pending) > 0 else read_line(0)
            if not line:
                break
            var idle_cancel = is_cancel_line(line.value())
            if idle_cancel[0]:
                print(idle_cancel_note(idle_cancel[1]))
                continue
            var rid = 0
            var prompt = List[Int]()
            var n = 0
            var spec = False
            var has_spec = False
            var stop = List[List[Int]]()
            var ckpt = List[Int]()
            var sample = default_sample_params()
            var save = String()
            var load = String()
            var prefix = False
            var sm = String()
            var sv = String()
            var sp = 0
            var sn = Int64(0)
            var embeds = List[String]()
            var req_prefill = False
            var err = parse_request(line.value(), rid, prompt, n, spec, has_spec, stop, ckpt, sample, save, load, prefix, sm, sv, sp, sn)
            if err == "":
                err = parse_embeds(line.value(), embeds)
            if err == "":
                var pfi = json_key(line.value(), "prefill")
                if pfi == -1:
                    req_prefill = False
                else:
                    var pb = line.value().as_bytes()
                    if pb[pfi] == 116:
                        req_prefill = True
                    elif pb[pfi] == 102:
                        req_prefill = False
                    else:
                        err = "prefill must be true or false"
            if err == "" and rid < 0:
                err = "id must be >= 0"
            if err == "" and n < 1:
                err = "n must be >= 1"
            if err == "":
                err = prompt_error(prompt, n, eng.kvmax)
            if err == "" and (sample.temperature > 0 or sample.presence_penalty != 0 or sample.frequency_penalty != 0 or sample.top_logprobs > 0 or sample.embed == 1 or sample.hidden == 1 or sample.logits_topk > 0):
                err = "q4x serves greedy tokens only: sampling, penalties, logprobs, hidden, embed are not wired"
            if err == "" and ((save != "" and save != "__mem__") or (load != "" and load != "__mem__")):
                err = "q4x state_save/state_load supports only __mem__ (in-process prefix reuse) in this build"
            if err == "" and eng.loop_pass_banks and eng.loop_depth > 1 and (save == "__mem__" or load == "__mem__"):
                err = "q4x: Q4X_LOOP_PASS_BANKS=1 does not support __mem__ prefix reuse yet"
            if err != "":
                print("{\"id\":" + String(rid) + ",\"error\":\"" + err + "\"}")
                continue
            # Sound: restore copies recurrent-state snapshots (all cross-token
            # state at hint + prompt-end positions), so automem may stay on
            # (the champion launcher sets Q4X_MEM_CACHE=1).
            var has_img = len(embeds) > 0
            var automem = env_on("Q4X_MEM_CACHE") and save == "" and load == "" and not has_img
            if has_img and (save == "__mem__" or load == "__mem__"):
                print("vision: state __mem__ ignored for image request, prefix checkpoints off")
            eng.reset(keep_mem=(load == "__mem__" or save == "__mem__" or automem) and not has_img)
            try:
                run(eng, prompt, n, force, "", rid, stop, pending, ckpt, save_mem=(save == "__mem__" or automem) and not has_img, load_mem=(load == "__mem__" or automem) and not has_img, embeds=embeds, prefill_req=req_prefill)
            except e:
                eng.mem_ok = False
                eng.snap_clear()
                print("{\"id\":" + String(rid) + ",\"error\":\"" + String(e) + "\"}")
        return
    if not env_on("Q4X_STDIN"):
        var prompt = List[Int]()
        for i in range(3, len(a)):
            prompt.append(Int(a[i]))
        run(eng, prompt, Int(a[2]), force, "", -1, nostop, nostr, List[Int]())
        return
    if eng.spec > 0:
        raise Error("q4x: Q4X_STDIN runs without Q4X_SPEC")
    var idx = open(getenv("Q4X_INDEX", "/dev/null"), "w")
    var sdir = getenv("Q4X_SOFT_OUT", "")
    var vdef = getenv("Q4X_VEC", "")
    var ckpt_path = getenv("Q4X_SLEEP_CKPT", "")
    if eng.full_mem_on and ckpt_path != "":
        eng.load_full_ckpt(ckpt_path)
    while True:
        var line = read_line(0)
        if not line:
            break
        var f = line.value().split(" ")
        if len(f) < 3:
            raise Error("q4x: stdin request needs TAG N_GEN [@VEC] TOK..., got: " + line.value())
        var i0 = 2
        _ = setenv("Q4X_VEC", vdef)
        var line_force = force.copy()
        if f[2].startswith("@FORCE="):
            line_force = List[Int]()
            var fs_line = String(f[2][byte=7:]).split(",")
            for fi in range(len(fs_line)):
                var tid = Int(fs_line[fi])
                if tid < 0 or tid >= VOCAB:
                    raise Error("q4x: @FORCE= token outside the vocabulary")
                line_force.append(tid)
            i0 = 3
        elif f[2].startswith("@"):
            _ = setenv("Q4X_VEC", String(f[2][byte=1:]))
            i0 = 3
        var prompt = List[Int]()
        for i in range(i0, len(f)):
            prompt.append(Int(f[i]))
        if sdir != "":
            _ = setenv("Q4X_SOFT_OUT", sdir + "/" + String(f[0]))
        var use_mem = env_on("Q4X_MEM_CACHE") and eng.pf and not env_on("Q4X_VEC")
        var stdin_ckpt = List[Int]()
        var ckpt_s = getenv("Q4X_MEM_CKPT", "")
        if use_mem and ckpt_s != "":
            for cs in ckpt_s.split(","):
                var cv = Int(cs)
                if cv > 0:
                    stdin_ckpt.append(cv)
        eng.reset(keep_mem=use_mem)
        var h0 = eng.hidn
        var a0 = eng.attn
        run(eng, prompt, Int(f[1]), line_force, String(f[0]), -1, nostop, nostr, stdin_ckpt, save_mem=use_mem, load_mem=use_mem)
        idx.write(String(f[0]), " ", eng.hidn - h0, " ", eng.attn - a0, "\n")
    idx.close()
    if eng.full_mem_on and ckpt_path != "" and eng.full_dirty:
        eng.save_full_ckpt(ckpt_path)


def stopped(gen: List[Int], stop: List[List[Int]]) -> Bool:
    for s in stop:
        if len(s) > 0 and len(s) <= len(gen):
            var hit = True
            for k in range(len(s)):
                if gen[len(gen) - len(s) + k] != s[k]:
                    hit = False
                    break
            if hit:
                return True
    return False


def run(mut eng: Q4X, prompt: List[Int], ngen: Int, force: List[Int], tag: String, rid: Int, stop: List[List[Int]], mut pending: List[String], ckpt: List[Int], save_mem: Bool = False, load_mem: Bool = False, embeds: List[String] = List[String](), prefill_req: Bool = False) raises:
    var use_pf = eng.pf or prefill_req
    var spec_eff = 0 if use_pf else eng.spec

    var has_img = len(embeds) > 0
    if eng.loop_pass_banks and eng.loop_depth > 1 and (save_mem or load_mem) and not has_img:
        raise Error("q4x: Q4X_LOOP_PASS_BANKS=1 does not support __mem__ prefix reuse yet")
    if getenv("Q4X_FORCE_LOGP", "0") == "1":
        if getenv("BARO_SERVE", "") == "1":
            raise Error("q4x: Q4X_FORCE_LOGP is CLI-only (not supported under BARO_SERVE=1)")
        if eng.spec > 0:
            raise Error("q4x: Q4X_FORCE_LOGP requires Q4X_SPEC=0")
        if len(force) == 0:
            raise Error("q4x: Q4X_FORCE_LOGP=1 requires non-empty Q4X_FORCE")
        if len(prompt) + len(force) > eng.kvmax:
            raise Error("q4x: Q4X_FORCE_LOGP prompt+force exceeds Q4X_TMAX")
    if rid < 0:
        var err = prompt_error(prompt, ngen, eng.kvmax)
        if err != "":
            raise Error("q4x: " + err)
    var reused = 0
    var memreq = (save_mem or load_mem) and use_pf and not has_img
    if memreq:
        print("q4x: mem ckpt hints", len(ckpt), ckpt[0] if len(ckpt) > 0 else -1, ckpt[len(ckpt) - 1] if len(ckpt) > 0 else -1)
    var lg = Vec()
    var full_hit = False
    if load_mem and not has_img and eng.full_mem_on:
        full_hit = eng.try_restore_full(prompt, lg)
        if full_hit:
            reused = len(prompt)
            print("q4x: mem prefix reuse", reused, "of", len(prompt), "tokens")
    if (not full_hit) and load_mem and not has_img:
        reused = eng.try_restore_mem(prompt)
        if reused > 0:
            print("q4x: mem prefix reuse", reused, "of", len(prompt), "tokens")
    if (not full_hit) and (save_mem or load_mem):
        if reused == 0:
            eng.snap_clear()
        var stops = List[Int]()
        var nh = len(ckpt)
        for k in range(nh):
            var c = ckpt[k]
            if c > reused and len(prompt) > c and (k == 0 or k >= nh - 5) and (len(stops) == 0 or c > stops[len(stops) - 1]):
                stops.append(c)
        stops.append(len(prompt))
        eng.snap_keep = stops.copy()
        if nh > 0:
            eng.snap_keep.append(ckpt[0])
    var t0 = perf_counter_ns()
    if full_hit:
        pass
    elif has_img:
        eng.stage_vision(prompt, embeds)
        for i in range(len(prompt)):
            var im = eng.imgmap[i]
            if im >= 0:
                var vrow = eng.imgrows[im].copy()
                lg = eng.step_vec(prompt[i], vrow)
            else:
                lg = eng.step(prompt[i])
    elif use_pf:
        if spec_eff > 0:
            raise Error("q4x: Q4X_SPEC runs the prompt with step(); unset Q4X_PREFILL")
        if memreq:
            lg = eng.prefill_mem(prompt, reused, ckpt)
        else:
            lg = eng.prefill(prompt, Int(getenv("Q4X_SEQ", String(len(prompt)))))
    else:
        if reused >= len(prompt) and len(prompt) > 0:
            var keep = len(prompt) - 1
            var nt = List[Int](capacity=keep)
            for j in range(keep):
                nt.append(prompt[j])
            eng.toks = nt^
            reused = keep
        for i in range(len(prompt)):
            if spec_eff != 0 and i != 0:
                eng.idsh.unsafe_ptr()[0] = Int32(prompt[i])
                eng.ctx.enqueue_copy(dst_buf=eng.idsd.create_sub_buffer[i32](0, 1), src_buf=eng.idsh.create_sub_buffer[i32](0, 1))
                eng.mtp_pass(1, Q4X.ia(eng.idsd), i)
            lg = eng.step(prompt[i])
            if (save_mem or load_mem) and (i + 1) in eng.snap_keep:
                eng.snap_take(i + 1)
    if save_mem and not has_img:
        # Snapshots taken during the prompt pass, before generation mutates state.
        eng.save_mem(prompt)
        if eng.full_mem_on and not full_hit:
            eng.save_full(prompt, lg)
    var nsoft = Int(getenv("Q4X_SOFT", "0"))
    if nsoft != 0:
        if spec_eff != 0 or has_img:
            raise Error("q4x: Q4X_SOFT steps run without Q4X_SPEC or vision")
        var sk = Int(getenv("Q4X_SOFT_K", "1024"))
        var snorm = Float32(atof(getenv("Q4X_SOFT_NORM", "0")))
        var sout = getenv("Q4X_SOFT_OUT", "")
        var rows = List[Float32]()
        var sids = String()
        for k in range(nsoft):
            var g = argmax(lg)
            var v = eng.soft_vec(lg, sk, snorm)
            if k == 0:
                print("soft k", sk, "norm", snorm, "first", v[0], v[1], v[2], v[3])
            rows.extend(v.copy())
            sids += ("," if k > 0 else "") + String(g)
            lg = eng.step_vec(g, v)
        print("soft ids", sids)
        if sout != "":
            with open(sout, "w") as f:
                f.write_bytes(Span[UInt8](unsafe_ptr=rows.unsafe_ptr().bitcast[UInt8](), length=len(rows) * 4))
            with open(sout + ".ids", "w") as f:
                f.write(sids + "\n")
    var vpath = getenv("Q4X_VEC", "")
    if vpath != "":
        if spec_eff != 0 or has_img:
            raise Error("q4x: Q4X_VEC steps run without Q4X_SPEC or vision")
        var vs = getenv("Q4X_VEC_IDS", "")
        if vs == "":
            with open(vpath + ".ids", "r") as f:
                vs = String(f.read().strip())
        var vids = vs.split(",")
        var raw: List[UInt8]
        with open(vpath, "r") as f:
            raw = f.read_bytes()
        var nr = len(raw) // (4 * H)
        if nr * 4 * H != len(raw) or nr != len(vids):
            raise Error("q4x: Q4X_VEC holds " + String(len(raw)) + " bytes, Q4X_VEC_IDS " + String(len(vids)) + " ids; need one f32 row of " + String(H) + " per id")
        var fp = raw.unsafe_ptr().bitcast[Float32]()
        for k in range(nr):
            var v = zeros(H)
            for i in range(H):
                v[i] = fp[k * H + i]
            lg = eng.step_vec(Int(vids[k]), v)
        _ = len(raw)
    eng.ctx.synchronize()
    var t1 = perf_counter_ns()
    var out = String("ids")
    var gen = List[Int]()
    var finish = "length"
    var dt = 0.0
    if getenv("Q4X_FORCE_LOGP", "0") == "1" and len(force) > 0 and len(lg) > 0:
        var sum_lp: Float64 = 0.0
        for fi in range(len(force)):
            if fi > 0:
                lg = eng.step(force[fi - 1])
            var tid = force[fi]
            var mx = lg[0]
            for j in range(1, len(lg)):
                if lg[j] > mx:
                    mx = lg[j]
            var s: Float64 = 0.0
            for j in range(len(lg)):
                s += exp(Float64(lg[j] - mx))
            var lp = Float64(lg[tid] - mx) - log(s)
            sum_lp += lp
            print("FORCE_LOGP step=" + String(fi) + " tok=" + String(tid) + " logp=" + String(lp))
        print("FORCE_LOGP_SUM sum=" + String(sum_lp) + " mean=" + String(sum_lp / Float64(len(force))) + " n=" + String(len(force)))
        if tag != "":
            print("FORCE_LOGP_TAG tag=" + tag + " sum=" + String(sum_lp) + " mean=" + String(sum_lp / Float64(len(force))) + " n=" + String(len(force)))
        return
    if (spec_eff != 0 or eng.dflash_on) and len(lg) != 0 and ngen != 0 and not has_img:
        var pmin = Float32(atof(getenv("Q4X_SPEC_P", "0.7")))
        var got = 0
        var rounds = 0
        var drafted = 0
        var accepted = 0
        var tdraft = 0
        var tver = 0
        var mver = 0
        var a0 = argmax(lg)
        out += " " + String(a0)
        got = 1
        var spec_stop = False
        if rid >= 0:
            print("{\"id\":" + String(rid) + ",\"tok\":" + String(a0) + "}")
            gen.append(a0)
            if stopped(gen, stop):
                finish = "stop"
                spec_stop = True
            elif cancel_pending(0, rid, pending):
                finish = "cancelled"
                spec_stop = True
        var g = force[0] if len(force) > 0 else a0
        var hist = List[Int]()
        hist.append(g)
        var pos = len(eng.toks)
        while got < ngen and not spec_stop:
            var spec_k = 7 if eng.dflash_on else spec_eff
            var k = min(spec_k, ngen - got - 1)
            var win = List[Int]()
            win.append(g)
            var td0 = perf_counter_ns()
            var apos = len(eng.toks) - 1
            if k > 0:
                comptime if not RT_CUDA:
                    if eng.dflash_on:
                        # taps were captured by the last forward() (prefill/verify/step)
                        var inj_n = 8 if apos + 1 >= 8 else apos + 1
                        var inj_pos0 = apos - inj_n + 1
                        eng.dflash_inject_window(inj_pos0, inj_n)
                        eng.df[0].draft(eng.ctx, g, apos)
                        var ids = eng.df[0].walk()
                        var nd = min(len(ids), k)
                        for j in range(nd):
                            win.append(ids[j])
                    else:
                        var nd = eng.draft(hist, pos - len(hist) + 1, k, pmin)
                        for j in range(nd):
                            if eng.vprh.unsafe_ptr()[j] < pmin:
                                break
                            win.append(Int(eng.vidh.unsafe_ptr()[j]))
                else:
                    var nd = eng.draft(hist, pos - len(hist) + 1, k, pmin)
                    for j in range(nd):
                        if eng.vprh.unsafe_ptr()[j] < pmin:
                            break
                        win.append(Int(eng.vidh.unsafe_ptr()[j]))
            drafted += len(win) - 1
            var td1 = perf_counter_ns()
            var m0 = eng.misses
            var a = eng.verify(win)
            tdraft += Int(td1 - td0)
            tver += Int(perf_counter_ns() - td1)
            mver += eng.misses - m0
            rounds += 1
            var n = 1
            while n < len(win):
                var want = force[got + n - 1] if got + n - 1 < len(force) else a[n - 1]
                if win[n] != want:
                    break
                n += 1
            comptime if not RT_CUDA:
                if eng.dflash_on and n > 1:
                    eng.dflash_inject_window(apos, n)
            eng.accept(n)
            accepted += n - 1
            hist = List[Int]()
            for j in range(1, n):
                hist.append(win[j])
            for j in range(n):
                if got < ngen:
                    out += " " + String(a[j])
                    got += 1
                    if rid >= 0:
                        print("{\"id\":" + String(rid) + ",\"tok\":" + String(a[j]) + "}")
                        gen.append(a[j])
                        if stopped(gen, stop):
                            finish = "stop"
                            spec_stop = True
                            break
                        if cancel_pending(0, rid, pending):
                            finish = "cancelled"
                            spec_stop = True
                            break
            g = force[got - 1] if got - 1 < len(force) else a[n - 1]
            hist.append(g)
            pos += n
        var t2 = perf_counter_ns()
        dt = Float64(t2 - t1) / 1e9
        print("spec rounds", rounds, "k", spec_eff, "pmin", pmin, "drafted", drafted, "accepted", accepted, "tokens/round", Float64(got - 1) / Float64(max(rounds, 1)), "draft ms/round", Float64(tdraft) / 1e6 / Float64(max(rounds, 1)), "verify ms/round", Float64(tver) / 1e6 / Float64(max(rounds, 1)), "verify misses/round", Float64(mver) / Float64(max(rounds, 1)), "gen ms/token", Float64(t2 - t1) / 1e6 / Float64(max(got - 1, 1)))
        comptime if LOGDE:
            var t = List[Int](length=DOV_W, fill=0)
            for il in range(NL):
                for c in range(DOV_W):
                    t[c] += eng.dov_s[il * DOV_W + c]
            print("draftov windows", eng.dov_s[NL * DOV_W], "dsum", eng.dov_s[NL * DOV_W + 1], "dsum_prev", eng.dov_s[NL * DOV_W + 2], "v", t[0], "vhit", t[1], "vhit_c1", t[2], "miss", t[3], "misshit", t[4], "misshit_c1", t[5], "missB", t[6], "savedB", t[7], "savedB_c1", t[8])
            for il in range(NL):
                var b = il * DOV_W
                print("draftov-layer", il, "v", eng.dov_s[b], "vhit", eng.dov_s[b + 1], "vhit_c1", eng.dov_s[b + 2], "miss", eng.dov_s[b + 3], "misshit", eng.dov_s[b + 4], "misshit_c1", eng.dov_s[b + 5])
    else:
        var nxt = argmax(lg) if len(lg) > 0 else 0
        var stopid = Int(getenv("Q4X_STOP", "-1"))
        for i in range(ngen):
            if len(lg) == 0:
                break
            out += " " + String(nxt)
            if nxt == stopid and i >= len(force):
                break
            if rid >= 0:
                print("{\"id\":" + String(rid) + ",\"tok\":" + String(nxt) + "}")
                gen.append(nxt)
                if stopped(gen, stop):
                    finish = "stop"
                    break
                if cancel_pending(0, rid, pending):
                    finish = "cancelled"
                    break
            if i + 1 < ngen:
                var fin = force[i] if i < len(force) else nxt
                if eng.devarg:
                    nxt = eng.step_id(fin)
                else:
                    lg = eng.step(fin)
                    nxt = argmax(lg)
        dt = Float64(perf_counter_ns() - t1) / 1e9
        print("gen ms/token", dt * 1e3 / Float64(max(ngen - 1, 1)))
    print(out if tag == "" else "out " + tag + " " + out)
    print("prompt", "prefill" if use_pf else "decode", "tokens", len(prompt), "sequences", eng.S, "R", 1 if len(prompt) == 1 or not use_pf else PF_R, "ms/token", Float64(t1 - t0) / 1e6 / Float64(max(len(prompt), 1)), "ms", Float64(t1 - t0) / 1e6)
    print("expert misses", eng.misses, "of", len(eng.toks) * NL * TOPK, "MB/token", Float64(eng.ebytes) / 1048576.0 / Float64(max(len(eng.toks), 1)), "cpu expert-rows", eng.cpun)
    var nt = Float64(max(len(eng.toks), 1))
    print("prof ms/token hc", Float64(eng.prof[0]) / 1e6 / nt, "ssm", Float64(eng.prof[1]) / 1e6 / nt, "attn", Float64(eng.prof[2]) / 1e6 / nt, "ffn", Float64(eng.prof[3]) / 1e6 / nt, "tokens", len(eng.toks), "total ms", Float64(eng.prof[0] + eng.prof[1] + eng.prof[2] + eng.prof[3]) / 1e6)
    comptime if COUNT_DISPATCH:
        var tot = 0
        var keys = List[String]()
        for e in eng.dc.items():
            keys.append(e.key)
            tot += e.value
        sort(keys)
        print("dispatch/token total", Float64(tot) / Float64(max(eng.dn, 1)), "forwards", eng.dn)
        for k in keys:
            print("dispatch", k, Float64(eng.dc[k]) / Float64(max(eng.dn, 1)))
    print("prof ffn ms/token router+group", Float64(eng.prof[4]) / 1e6 / nt, "fetch+upload", Float64(eng.prof[5]) / 1e6 / nt, "gemms", Float64(eng.prof[6]) / 1e6 / nt)
    print("prof ple host ms/token", Float64(eng.prof[7]) / 1e6 / nt, "prefetch", 1 if eng.ple_pf else 0)
    print("loop_act depth", eng.loop_depth, "mix", 1 if eng.loop_mix_on else 0, "pass_banks", 1 if eng.loop_pass_banks else 0, "calls", eng.loop_calls)
    eng.page_report(len(eng.toks))
    if rid >= 0:
        print("{\"id\":" + String(rid) + ",\"done\":true,\"n\":" + String(len(gen)) + ",\"prefill_s\":" + String(Float64(t1 - t0) / 1e9) + ",\"decode_s\":" + String(dt) + ",\"tok_s\":" + String(Float64(len(gen) - 1) / dt if len(gen) > 1 else 0.0) + ",\"finish\":\"" + finish + "\"}")
