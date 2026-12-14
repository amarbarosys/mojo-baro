"""CPU test of xalign.align: hand cases from docs/design/xfuse.md 6.4.

Build and run: mojo build miniagi/xfuse/test_xalign.mojo -I miniagi/xfuse -o .work/xfuse/t5/test_xalign
"""
from xalign import align


def lst(*xs: Int) -> List[Int]:
    var o = List[Int]()
    for x in xs:
        o.append(x)
    return o^


def check(name: String, got: List[Int], want: List[Int]) raises:
    var ok = len(got) == len(want)
    if ok:
        for i in range(len(got)):
            if got[i] != want[i]:
                ok = False
    if not ok:
        var a = String()
        var b = String()
        for x in got:
            a += String(x) + " "
        for x in want:
            b += String(x) + " "
        raise Error("FAIL " + name + ": got [" + a + "] want [" + b + "]")
    print("PASS", name)


def main() raises:
    check("equal splits", align(lst(3, 6, 9), lst(3, 6, 9)), lst(0, 1, 2))
    check("one speaker token over three member tokens (tie to later row)", align(lst(2, 4, 6), lst(6)), lst(2))
    check("two speaker tokens inside one member token", align(lst(6), lst(3, 6)), lst(0, 0))
    check("boundary inside a member token goes to the larger overlap", align(lst(4, 8), lst(2, 4, 6, 8)), lst(0, 0, 1, 1))
    check("speaker token straddling a boundary, tie to later row", align(lst(3, 6), lst(2, 4, 6)), lst(0, 1, 1))
    check("totals differ (10 against 6), both scaled by their last entry", align(lst(5, 10), lst(3, 6)), lst(0, 1))
    check("member BOS row of zero length is never chosen", align(lst(0, 3, 6), lst(3, 6)), lst(1, 2))
    check("speaker lists of different totals, finer member rows", align(lst(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), lst(4, 10)), lst(3, 9))
    var failed = False
    try:
        _ = align(List[Int](), lst(1))
    except:
        failed = True
    if not failed:
        raise Error("FAIL empty list: align accepted an empty member list")
    print("PASS empty member list refused")
    print("PASS test_xalign 9/9")
