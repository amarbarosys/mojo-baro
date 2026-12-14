"""Build the muse-glimmer engine pack from a quantized GGUF, with zero copy of the weights.

The pack is a directory:
  pack.bin     symlink to the GGUF (the engine reads tensor bytes in place)
  index.txt    one line per tensor: name gtype file_offset nbytes
  profile.txt  one line per layer: L il kind slot ffn (kind S = sliding window, F = full)
  profile.mojo comptime shapes for serve/muse_glimmer.mojo

Usage: .work/muse-glimmer-pack /abs/MODEL.gguf OUTDIR [--tmax N]
Build: ./.venv/bin/mojo build tools/muse-glimmer-pack.mojo -I serve -I tools -o .work/muse-glimmer-pack
"""
from std.ffi import external_call
from std.sys import argv, exit, stderr
from gguf_reader import GGUFModel

comptime T_F32 = 0
comptime T_F16 = 1
comptime T_Q8_0 = 8
comptime T_Q4_K = 12
comptime T_Q5_K = 13
comptime T_Q6_K = 14


def tensor_nbytes(gt: Int, d0: Int, d1: Int) raises -> Int:
    var n = d0 * max(d1, 1)
    if gt == T_F32:
        return n * 4
    if gt == T_F16:
        return n * 2
    if gt == T_Q8_0:
        return (n // 32) * 34
    if gt == T_Q4_K:
        return (n // 256) * 144
    if gt == T_Q5_K:
        return (n // 256) * 176
    if gt == T_Q6_K:
        return (n // 256) * 210
    raise Error("unsupported gtype " + String(gt))


def want(m: GGUFModel, name: String, d0: Int, d1: Int, allow_quant: Bool, mut seen: Int, mut nbytes: Int, mut out: String) raises:
    if name not in m.tensor_type:
        raise Error("missing tensor " + name)
    var dims = m.tensor_dims[name].copy()
    var t = m.tensor_type[name]
    var shape_ok = dims[0] == d0 and ((d1 == 0 and len(dims) == 1) or (d1 > 0 and len(dims) == 2 and dims[1] == d1))
    if not shape_ok:
        raise Error(name + ": dims " + String(dims[0]) + "x" + String(dims[1] if len(dims) > 1 else 0)
            + ", expected " + String(d0) + "x" + String(d1))
    if not allow_quant and t != T_F32:
        raise Error(name + ": expected F32 (0), got " + String(t))
    var n = tensor_nbytes(t, d0, d1)
    out += name + " " + String(t) + " " + String(m.data_start + m.tensor_off[name]) + " " + String(n) + "\n"
    seen += 1
    nbytes += n


def main() raises:
    var av = argv()
    if len(av) < 3 or not String(av[1]).startswith("/"):
        print("usage: muse-glimmer-pack /abs/MODEL.gguf OUTDIR [--tmax N]", file=stderr)
        exit(2)
    var src = String(av[1])
    var outdir = String(av[2])
    var tmax = 16384
    if len(av) == 5 and String(av[3]) == "--tmax":
        tmax = Int(String(av[4]))
    var m = GGUFModel(src)
    if m.arch != "muse-glimmer":
        raise Error("arch " + m.arch + " is not muse-glimmer")

    var nl = m.akv_int("block_count", 0)
    var h = m.akv_int("embedding_length", 0)
    var nqh = m.akv_int("attention.head_count", 0)
    var nkvh = m.akv_int("attention.head_count_kv", 0)
    var hd = m.akv_int("attention.key_length", 128)
    var win = m.akv_int("attention.sliding_window", 2048)
    var ffn = m.akv_int("feed_forward_length", 19968)
    var vocab = m.tensor_dims["token_embd.weight"][1]

    var pat_key = "muse-glimmer.attention.sliding_window_pattern"
    var has_pat = pat_key in m.int_arrays
    var pat = m.int_arrays[pat_key].copy() if has_pat else List[Int]()

    var idx = String()
    var prof = String()
    var seen = 0
    var nbytes = 0
    var ns = 0
    var nf = 0
    for il in range(nl):
        var swa = (pat[il] == 1) if has_pat else ((il % 4) != 3)
        var s: Int
        if swa:
            s = ns
            ns += 1
        else:
            s = nf
            nf += 1
        prof += "L " + String(il) + " " + ("S" if swa else "F") + " " + String(s) + " " + String(ffn) + "\n"
        var b = "blk." + String(il) + "."
        want(m, b + "attn_norm.weight", h, 0, False, seen, nbytes, idx)
        want(m, b + "attn_q.weight", h, nqh * hd, True, seen, nbytes, idx)
        want(m, b + "attn_k.weight", h, nkvh * hd, True, seen, nbytes, idx)
        want(m, b + "attn_v.weight", h, nkvh * hd, True, seen, nbytes, idx)
        want(m, b + "attn_gate.weight", h, nqh * hd, True, seen, nbytes, idx)
        want(m, b + "attn_q_norm.weight", hd, 0, False, seen, nbytes, idx)
        want(m, b + "attn_k_norm.weight", hd, 0, False, seen, nbytes, idx)
        want(m, b + "attn_output.weight", nqh * hd, h, True, seen, nbytes, idx)
        want(m, b + "post_attention_norm.weight", h, 0, False, seen, nbytes, idx)
        want(m, b + "ffn_norm.weight", h, 0, False, seen, nbytes, idx)
        want(m, b + "ffn_gate.weight", h, ffn, True, seen, nbytes, idx)
        want(m, b + "ffn_up.weight", h, ffn, True, seen, nbytes, idx)
        want(m, b + "ffn_down.weight", ffn, h, True, seen, nbytes, idx)
        want(m, b + "post_ffw_norm.weight", h, 0, False, seen, nbytes, idx)

    want(m, "token_embd.weight", h, vocab, True, seen, nbytes, idx)
    want(m, "output_norm.weight", h, 0, False, seen, nbytes, idx)
    want(m, "output.weight", h, vocab, True, seen, nbytes, idx)
    if seen != len(m.tensor_names):
        raise Error("accounted for " + String(seen) + " of " + String(len(m.tensor_names)) + " tensors")

    var link = outdir + "/pack.bin"
    if external_call["symlink", Int32](src.as_c_string_slice().unsafe_ptr(), link.as_c_string_slice().unsafe_ptr()) != 0:
        raise Error("symlink " + link + " failed (exists already?)")
    with open(outdir + "/index.txt", "w") as f:
        f.write(idx)
    with open(outdir + "/profile.txt", "w") as f:
        f.write(prof)

    var eps = m.akv_float("attention.layer_norm_rms_epsilon", 1e-6)
    var base_s = m.akv_float("rope.freq_base_swa", 500000.0)
    var lscale = m.akv_float("logit_scale", 0.1961161345243454)
    var softcap = m.akv_float("final_logit_softcapping", 20.0)

    var p = String("# generated by tools/muse-glimmer-pack.mojo from ") + src + " -- do not hand-edit\n"
    p += "comptime H = " + String(h) + "\ncomptime VOCAB = " + String(vocab) + "\ncomptime NL = " + String(nl) + "\n"
    p += "comptime NQH = " + String(nqh) + "\ncomptime NKVH = " + String(nkvh) + "\ncomptime HD = " + String(hd) + "\n"
    p += "comptime WIN = " + String(win) + "\ncomptime FFN_MAX = " + String(ffn) + "\n"
    p += "comptime NS_SLOTS = " + String(ns) + "\ncomptime NF_SLOTS = " + String(nf) + "\n"
    p += "comptime EPS = Float32(" + String(eps) + ")\n"
    p += "comptime BASE_S = Float32(" + String(base_s) + ")\n"
    p += "comptime LOGIT_SCALE = Float32(" + String(lscale) + ")\n"
    p += "comptime SOFTCAP = Float32(" + String(softcap) + ")\n"
    p += "comptime TMAX = " + String(tmax) + "\n"
    with open(outdir + "/profile.mojo", "w") as f:
        f.write(p)
    print("muse-glimmer-pack:", seen, "tensors,", nbytes, "bytes, layers", nl, "S slots", ns, "F slots", nf, "-> " + outdir)
