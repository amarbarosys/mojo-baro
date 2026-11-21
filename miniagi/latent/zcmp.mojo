"""zcmp A.f32 B.f32 V [TOL]: two logit dumps ([rows, V] fp32, run.mojo zdump=) compared.
Prints bytes-equal, max |a - b|, the row argmax agreement, and PASS when max |a - b| <= TOL (TOL omitted: byte equality)."""
from std.sys import argv


def main() raises:
    var a = argv()
    var ra = open(String(a[1]), "r").read_bytes()
    var rb = open(String(a[2]), "r").read_bytes()
    var v = Int(String(a[3]))
    var tol = Float64(String(a[4])) if len(a) > 4 else -1.0
    if len(ra) != len(rb) or len(ra) % (4 * v) != 0:
        raise Error("FAIL zcmp: sizes " + String(len(ra)) + " vs " + String(len(rb)) + " (V " + String(v) + ")")
    var x = ra.unsafe_ptr().unsafe_bitcast[Float32]()
    var y = rb.unsafe_ptr().unsafe_bitcast[Float32]()
    var n = len(ra) // 4
    var same = True
    for i in range(len(ra)):
        if ra[i] != rb[i]:
            same = False
            break
    var worst = Float64(0)
    var agree = 0
    var rows = n // v
    for r in range(rows):
        var ba = 0
        var bb = 0
        for j in range(v):
            var d = abs(Float64(x[r * v + j]) - Float64(y[r * v + j]))
            if d != d:
                raise Error("FAIL zcmp: NaN at row " + String(r))
            worst = max(worst, d)
            if x[r * v + j] > x[r * v + ba]:
                ba = j
            if y[r * v + j] > y[r * v + bb]:
                bb = j
        agree += Int(ba == bb)
    var ok = same if tol < 0 else worst <= tol
    print("ZCMP bytes_equal", same, "max_abs", worst, "argmax_agree", agree, "of", rows, "tol", tol, "PASS" if ok else "FAIL")
    if not ok:
        raise Error("FAIL zcmp")
