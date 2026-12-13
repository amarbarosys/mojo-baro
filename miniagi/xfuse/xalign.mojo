"""C2C string-coverage alignment (docs/design/xfuse.md 6.4), the one place this rule lives.

mo[r] = cumulative end byte offset of member row r's token, so[j] = cumulative end byte offset of speaker token j.
Both are scaled by their own last entry; for speaker token j the source row is the member row whose byte span
overlaps the speaker token's span most, ties to the larger row (it has seen every byte of the token).
Overlaps compare exactly: span ends are multiplied by the other list's last entry, so all arithmetic is Int.
"""


def align(mo: List[Int], so: List[Int]) raises -> List[Int]:
    if len(mo) == 0 or len(so) == 0:
        raise Error("FAIL align: empty span list")
    var lm = mo[len(mo) - 1]
    var ls = so[len(so) - 1]
    if lm <= 0 or ls <= 0:
        raise Error("FAIL align: last offset must be positive")
    var out = List[Int](capacity=len(so))
    var r0 = 0
    for j in range(len(so)):
        var s0 = (so[j - 1] if j > 0 else 0) * lm
        var s1 = so[j] * lm
        while r0 + 1 < len(mo) and mo[r0] * ls <= s0:
            r0 += 1
        var best = r0
        var best_ov = -1
        var r = r0
        while r < len(mo):
            var m0 = (mo[r - 1] if r > 0 else 0) * ls
            var m1 = mo[r] * ls
            if m0 >= s1:
                break
            var ov = min(s1, m1) - max(s0, m0)
            if ov >= best_ov and ov > 0:
                best_ov = ov
                best = r
            r += 1
        out.append(best)
    return out^
