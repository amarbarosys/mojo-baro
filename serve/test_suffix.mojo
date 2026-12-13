from std.testing import assert_true, assert_equal
import std.random as random
from std.os import remove
from suffix import SuffixIndex, SUF_TAIL


def brute(corpus: List[Int32], context: List[Int], limit: Int, min_len: Int, mut match_len: Int) -> List[Int]:
    # longest tail suffix (<= SUF_TAIL) that occurs inside one document; continuation of its latest occurrence
    var out = List[Int]()
    var n = len(context)
    match_len = 0
    var top = min(SUF_TAIL, n)
    var l = top
    while l >= 1:
        var latest = -1
        for end in range(l - 1, len(corpus)):
            var ok = True
            for j in range(l):
                var c = corpus[end - l + 1 + j]
                if c < 0 or Int(c) != context[n - l + j]:
                    ok = False
                    break
            if ok:
                latest = end
        if latest >= 0:
            match_len = l
            if l >= max(min_len, 1):
                var take = min(limit, l)
                var j = latest + 1
                while j < len(corpus) and len(out) < take and corpus[j] >= 0:
                    out.append(Int(corpus[j]))
                    j += 1
            return out^
        l -= 1
    return out^


def rand_doc(alpha: Int, lo: Int, hi: Int) -> List[Int]:
    var n = Int(random.random_ui64(UInt64(lo), UInt64(hi)))
    var d = List[Int]()
    for _ in range(n):
        d.append(Int(random.random_ui64(0, UInt64(alpha - 1))))
    return d^


def check_queries(idx: SuffixIndex, alpha: Int, rounds: Int, tag: String) raises:
    for _ in range(rounds):
        var ctx = rand_doc(alpha, 1, 40)
        # half of the contexts are cut from the corpus itself so that long matches happen
        if Int(random.random_ui64(0, 1)) == 1 and len(idx.ids) > 8:
            var s = Int(random.random_ui64(0, UInt64(len(idx.ids) - 2)))
            var cut = List[Int]()
            var j = s
            while j < len(idx.ids) and len(cut) < 36 and idx.ids[j] >= 0:
                cut.append(Int(idx.ids[j]))
                j += 1
            if len(cut) > 0:
                ctx = cut^
        var limit = Int(random.random_ui64(1, 8))
        var min_len = Int(random.random_ui64(1, 4))
        var want_len = 0
        var want = brute(idx.ids, ctx, limit, min_len, want_len)
        var got_len = 0
        var got = idx.propose(ctx, limit, min_len, got_len)
        assert_equal(got_len, want_len, tag + ": match length")
        assert_equal(len(got), len(want), tag + ": proposal length")
        for k in range(len(want)):
            assert_equal(got[k], want[k], tag + ": proposal id")


def main() raises:
    random.seed(4242)
    # 1. random corpora over small alphabets, queried after every document
    for alpha in [2, 3, 5, 9]:
        var idx = SuffixIndex(1000000)
        for _ in range(30):
            idx.extend(rand_doc(alpha, 1, 60))
            check_queries(idx, alpha, 25, "alpha " + String(alpha))
    # 2. the corpus cap: past cap tokens the newest half is rebuilt, queries still equal the brute force on what is kept
    var capped = SuffixIndex(300)
    for _ in range(40):
        capped.extend(rand_doc(4, 20, 60))
        assert_true(capped.tokens() <= 300, "cap holds")
        check_queries(capped, 4, 8, "capped")
    assert_true(capped.rebuilds >= 2, "the cap rebuilt more than once")
    # 3. file round trip: BSUF01 save, load, same answers
    var path = ".work/feat/loop/out/test_suffix.bsuf"
    var a = SuffixIndex(1000000)
    for _ in range(10):
        a.extend(rand_doc(5, 5, 50))
    a.save(path)
    var b = SuffixIndex(1000000)
    var n = b.load(path)
    assert_equal(n, a.tokens(), "loaded token count")
    for i in range(a.tokens()):
        assert_equal(a.ids[i], b.ids[i], "loaded id")
    check_queries(b, 5, 40, "loaded")
    remove(path)
    # 4. a damaged file is refused with a named error
    var bad = False
    try:
        with open(path, "w") as f:
            f.write("BSUF99\x00\x00")
        _ = b.load(path)
    except e:
        bad = "BSUF01" in String(e)
    remove(path)
    assert_true(bad, "wrong magic is refused by name")
    # 5. empty index and empty context propose nothing
    var empty = SuffixIndex(100)
    var ml = 0
    assert_equal(len(empty.propose([1, 2, 3], 4, 1, ml)), 0)
    assert_equal(len(a.propose(List[Int](), 4, 1, ml)), 0)
    # 6. falsifier: a hand-made corpus has its own answer
    var h = SuffixIndex(1000)
    h.extend([1, 2, 3, 4, 5])
    h.extend([1, 2, 3, 9, 9])
    var got = h.propose([7, 1, 2, 3], 4, 1, ml)
    assert_equal(ml, 3, "hand corpus match length")
    assert_equal(len(got), 2, "hand corpus continuation is the most recent one, cut at the separator")
    assert_equal(got[0], 9)
    assert_equal(got[1], 9)
    print("PASS suffix: automaton equals the brute-force matcher on random corpora, cap rebuild, BSUF01 round trip, refusals")
