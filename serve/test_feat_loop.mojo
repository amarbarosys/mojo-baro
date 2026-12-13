from std.testing import assert_true, assert_equal
from feat_loop import scan_loop, pop_best, sort_priority, cont_line, prompt_len, Think, DraftStats, draft_propose, req_priority, think_arm_error, shaping_keys
from suffix import SuffixIndex


def main() raises:
    # request keys
    var plain = scan_loop("{\"id\":1,\"prompt\":[1,2],\"n\":4}")
    assert_equal(plain.shape, "")
    assert_true(not plain.dola and not plain.has_regex and not plain.lora and not plain.think_any())
    assert_equal(plain.priority, 5)
    assert_equal(plain.err, "")
    assert_equal(plain.refuse_seqs(), "")
    assert_equal(plain.refuse_single(), "")
    for k in shaping_keys():
        var r = scan_loop("{\"id\":1,\"" + k + "\":1}")
        assert_equal(r.shape, k, "shaping key " + k)
        assert_true(r.spec_off(), "spec off for " + k)
        assert_true(k in r.refuse_seqs(), "named refusal for " + k)
    var rg = scan_loop("{\"id\":1,\"regex\":\"[0-9]{3}\",\"jump_forward\":false,\"draft\":\"suffix\",\"priority\":9}")
    assert_true(rg.has_regex and rg.regex == "[0-9]{3}" and rg.spec_off())
    assert_equal(rg.jump, 0)
    assert_equal(rg.draft, "suffix")
    assert_equal(rg.priority, 9)
    assert_true("regex" in rg.refuse_seqs())
    var th = scan_loop("{\"think_budget\":50,\"think_entropy\":0.3,\"think_entropy_run\":8,\"think_end\":[151668],\"think_close\":[151668,271]}")
    assert_equal(th.budget, 50)
    assert_equal(th.erun, 8)
    assert_equal(len(th.think_end), 1)
    assert_equal(th.think_close[1], 271)
    assert_true(th.spec_off() and th.think_any())
    assert_equal(think_arm_error(th), "")
    assert_true("think_end" in think_arm_error(scan_loop("{\"think_budget\":5}")))
    assert_true(scan_loop("{\"lora\":[[\"a\",1]]}").lora)
    assert_true("lora" in scan_loop("{\"lora\":[]}").refuse_single())
    assert_true(scan_loop("{\"dola_layer\":3}").dola)
    # range errors name their key
    assert_true("priority" in scan_loop("{\"priority\":12}").err)
    assert_true("draft" in scan_loop("{\"draft\":\"fast\"}").err)
    assert_true("think_budget" in scan_loop("{\"think_budget\":-2}").err)
    assert_true("think_entropy_run" in scan_loop("{\"think_entropy_run\":0}").err)
    assert_true("regex" in scan_loop("{\"regex\":\"\"}").err)
    # priority order: higher first, FIFO inside one priority, cancel before all
    var q = List[String]()
    q.append("{\"id\":1,\"priority\":3}")
    q.append("{\"id\":2}")
    q.append("{\"id\":3,\"priority\":9}")
    q.append("{\"id\":4,\"priority\":9}")
    q.append("{\"cancel\":2}")
    var order = List[String]()
    while len(q) > 0:
        order.append(pop_best(q))
    assert_true("cancel" in order[0], "cancel first")
    assert_true("\"id\":3" in order[1] and "\"id\":4" in order[2], "same priority keeps arrival order")
    assert_true("\"id\":2" in order[3] and "\"id\":1" in order[4], "default 5 before 3")
    assert_equal(req_priority("{\"id\":1}"), 5)
    var sq = List[String]()
    sq.append("{\"id\":1,\"priority\":3}")
    sq.append("{\"id\":2}")
    sq.append("{\"id\":3,\"priority\":9}")
    sq.append("{\"id\":4}")
    sort_priority(sq)
    assert_true("\"id\":3" in sq[0] and "\"id\":2" in sq[1] and "\"id\":4" in sq[2] and "\"id\":1" in sq[3], "stable sort by priority")
    # parked sequence line: prompt grows, n shrinks, every other field kept (both key orders)
    var l1 = "{\"id\":7,\"prompt\":[1,2,3],\"n\":100,\"stop\":[[9]],\"temperature\":0.8,\"seed\":5}"
    var c1 = cont_line(l1, [1, 2, 3, 40, 41], 97)
    assert_equal(c1, "{\"id\":7,\"prompt\":[1,2,3,40,41],\"n\":97,\"stop\":[[9]],\"temperature\":0.8,\"seed\":5}")
    var l2 = "{\"id\":7,\"n\":100,\"prompt\":[1,2,3],\"seed\":5}"
    assert_equal(cont_line(l2, [1, 2, 3, 40], 99), "{\"id\":7,\"n\":99,\"prompt\":[1,2,3,40],\"seed\":5}")
    assert_equal(prompt_len(l1), 3)
    assert_equal(cont_line("{\"id\":7}", [1], 1), "")
    # thinking span
    var t = Think()
    t.on = True
    t.in_think = True
    t.budget = 4
    t.end_ids.append(99)
    for i in range(3):
        t.see(10 + i)
    assert_equal(t.due(), "")
    t.see(13)
    assert_equal(t.due(), "budget")
    assert_equal(t.tokens, 4)
    var n = Think()
    n.on = True
    n.in_think = True
    n.budget = 10
    n.end_ids.append(99)
    n.see(1)
    n.see(99)
    assert_true(not n.in_think, "natural end closes the span")
    assert_equal(n.due(), "")
    n.see(5)
    assert_equal(n.tokens, 2, "tokens after the span are not counted")
    var two = Think()
    two.in_think = True
    two.end_ids.append(7)
    two.end_ids.append(8)
    two.see(7)
    assert_true(two.in_think)
    two.see(8)
    assert_true(not two.in_think, "two-id end")
    var e = Think()
    e.in_think = True
    e.thr = 0.5
    e.run = 3
    e.entropy(0.1)
    e.entropy(0.2)
    assert_equal(e.due(), "")
    e.entropy(0.9)
    e.entropy(0.1)
    e.entropy(0.1)
    assert_equal(e.due(), "")
    e.entropy(0.1)
    assert_equal(e.due(), "entropy")
    var z = Think()
    z.in_think = True
    z.thr = 0.0
    z.run = 1
    for _ in range(50):
        z.entropy(0.0)
    assert_equal(z.due(), "", "a threshold of 0 never fires")
    # draft sources: suffix first, then prompt lookup
    var suf = SuffixIndex(1000)
    suf.extend([5, 6, 7, 8, 9])
    var src = 0
    var hist = List[Int]()
    hist.append(1)
    hist.append(5)
    hist.append(6)
    hist.append(7)
    var p = draft_propose(hist, suf, True, True, 4, 3, 1, src)
    assert_equal(src, 2)
    assert_equal(len(p), 2, "continuation stops at the document separator")
    assert_equal(p[0], 8)
    var h2 = List[Int]()
    for v in [1, 2, 3, 4, 1, 2]:
        h2.append(v)
    p = draft_propose(h2, suf, True, True, 2, 3, 1, src)
    assert_equal(src, 1, "suffix has no match, prompt lookup answers")
    assert_equal(p[0], 3)
    p = draft_propose(h2, suf, True, False, 2, 3, 1, src)
    assert_equal(len(p), 0)
    assert_equal(src, 0)
    p = draft_propose(hist, suf, False, True, 4, 3, 1, src)
    assert_equal(len(p), 0, "ngram only: no repeat in the history")
    # done word
    var ds = DraftStats()
    assert_equal(ds.json(), "")
    ds.on = True
    ds.add(1, 4, 3)
    ds.add(2, 5, 5)
    ds.add(0, 2, 1)
    assert_equal(ds.json(), ",\"draft_src\":{\"mtp\":[2,1],\"ngram\":[4,3],\"suffix\":[5,5]}")
    print("PASS feat_loop: key scan, named refusals, priority order, thinking span, draft source order, draft_src word")
