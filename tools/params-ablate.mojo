# params-ablate: zero FFN units in a Metis x4096 params.f32 (sleep round 2, arm S1).
#   params-ablate IN.f32 OUT.f32 UNITS.tsv     UNITS: "layer unit" per line (whitespace separated, extra columns ignored)
# Layout = miniagi/latent/gguf_qwen3.mojo (the exporter): layer l at V*D + l*LAYER, LAYER = 2D + 4DD + 3DF, the down
# matrix at +2D + 4DD + 2DF stored [FF, D] (in, out), so unit j's output row is D contiguous floats; zeroing it removes
# the unit from the residual stream exactly (gate and up rows are left as they are).
from std.sys import argv

comptime V = 8192
comptime D = 1024
comptime FF = 2816
comptime NL = 5
comptime DD = D * D
comptime DF = D * FF
comptime LAYER = 2 * D + 4 * DD + 3 * DF


def main() raises:
    var a = argv()
    if len(a) != 4:
        raise Error("usage: params-ablate IN.f32 OUT.f32 UNITS.tsv")
    var raw = open(String(a[1]), "r").read_bytes()
    if len(raw) < (V * D + NL * LAYER + D) * 4:
        raise Error("FAIL params: " + String(len(raw)) + " bytes, too short for the x4096 layout")
    var p = raw.unsafe_ptr().bitcast[Float32]()
    var n = 0
    for ln in open(String(a[3]), "r").read().splitlines():
        var w = String(ln).replace("\t", " ").split()  # split() alone does not split on tabs
        if len(w) < 2:
            continue
        var l = Int(String(w[0]))
        var j = Int(String(w[1]))
        if l < 0 or l >= NL or j < 0 or j >= FF:
            raise Error("FAIL unit: " + String(ln))
        var o = V * D + l * LAYER + 2 * D + 4 * DD + 2 * DF + j * D
        for c in range(D):
            p[o + c] = 0.0
        n += 1
    with open(String(a[2]), "w") as f:
        f.write_bytes(raw)
    print("zeroed", n, "units ->", String(a[2]))
