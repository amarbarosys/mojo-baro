"""benchprep: baro-bench part 1, zero-shot likelihood tasks in lm-eval-harness formats, for run.mojo score=REQ.

    benchprep build TOK.json BENCHDIR S OUT.req    ARC-Easy, ARC-Challenge (test), PIQA (valid), LAMBADA (openai test)
    benchprep report OUT.req SCORES                per task: acc, acc_norm (log p / continuation bytes); LAMBADA acc + ppl
    benchprep gbuild TOK.json GSM8K_TEST.jsonl TOOLS OUT.greq   part 2 prompts (chat template, system turn, calc tool if TOOLS=1)
    benchprep greport GSM8K_TEST.jsonl GEN.out    GSM8K exact match (answer after the last </think>), tool-call validity
    benchprep gtest GSM8K_TEST.jsonl              gates: calc reproduces the test set's <<expr=val>> notes; extraction of
                                                  gold-formatted outputs scores 1.0

Formats: ARC "Question: Q\\nAnswer:" + " CHOICE"; PIQA "Question: GOAL\\nAnswer:" + " SOL"; LAMBADA text up to the last space
+ " LASTWORD" (one candidate, acc = every word token is the argmax). Context keeps its last tokens when ctx + cont > S + 1.
Request: int32 count, then per candidate task item choice gold nctx ncont nbytes and the nctx + ncont ids.
HellaSwag is out: its repo is DMCA-blocked (WikiHow text).
"""
from std.sys import argv
from std.math import exp
from json import parse
from tokenizers import Tokenizer
from cotfmt import sys_turn, gsm_rows
from calc import calc, same_number

comptime TASKS = 4


def task_name(t: Int) -> String:
    if t == 0:
        return "arc_easy"
    if t == 1:
        return "arc_challenge"
    if t == 2:
        return "piqa"
    return "lambada"


def add(mut q: List[Int32], mut tk: Tokenizer, task: Int, item: Int, choice: Int, gold: Bool, ctx: String, cont: String, S: Int) raises:
    var c = tk.encode(ctx)
    var d = tk.encode(cont)
    var keep = min(len(c), S + 1 - len(d))
    q.append(Int32(task))
    q.append(Int32(item))
    q.append(Int32(choice))
    q.append(Int32(Int(gold)))
    q.append(Int32(keep))
    q.append(Int32(len(d)))
    q.append(Int32(cont.byte_length()))
    for i in range(len(c) - keep, len(c)):
        q.append(Int32(c[i]))
    for i in d:
        q.append(Int32(i))


def lines(path: String) raises -> List[String]:
    var o = List[String]()
    for l in open(path, "r").read().split("\n"):
        if l.byte_length() > 0:
            o.append(String(l))
    return o^


def build(tokp: String, dir: String, S: Int, dst: String) raises:
    var tk = Tokenizer(tokp)
    var q = List[Int32]()
    q.append(0)
    var n = 0
    for t in range(2):
        var item = 0
        for l in lines(dir + "/" + ("arc-easy" if t == 0 else "arc-challenge") + "_test.jsonl"):
            var j = parse(l)
            var ch = j.get("choices")
            var txt = ch.get("text")
            var lab = ch.get("label")
            var key = j.get("answerKey").str()
            var ctx = "Question: " + j.get("question").str() + "\nAnswer:"
            for k in range(txt.len()):
                add(q, tk, t, item, k, lab.at(k).str() == key, ctx, " " + txt.at(k).str(), S)
                n += 1
            item += 1
    var labs = lines(dir + "/piqa_valid_labels.lst")
    var pl = lines(dir + "/piqa_valid.jsonl")
    for i in range(len(pl)):
        var j = parse(pl[i])
        var ctx = "Question: " + j.get("goal").str() + "\nAnswer:"
        var g = Int(labs[i].strip())
        add(q, tk, 2, i, 0, g == 0, ctx, " " + j.get("sol1").str(), S)
        add(q, tk, 2, i, 1, g == 1, ctx, " " + j.get("sol2").str(), S)
        n += 2
    var ll = lines(dir + "/lambada_test.jsonl")
    for i in range(len(ll)):
        var t = parse(ll[i]).get("text").str()
        var sp = t.rfind(" ")
        add(q, tk, 3, i, 0, True, String(t[byte=0:sp]), String(t[byte=sp:]), S)
        n += 1
    q[0] = Int32(n)
    var f = open(dst, "w")
    f.write_bytes(le32(q))
    f.close()
    print("benchprep build:", n, "candidates ->", dst)


def le32(q: List[Int32]) -> List[UInt8]:
    var o = List[UInt8](capacity=len(q) * 4)
    for x in q:
        var u = UInt32(x)
        o.append(UInt8(u & 255))
        o.append(UInt8((u >> 8) & 255))
        o.append(UInt8((u >> 16) & 255))
        o.append(UInt8(u >> 24))
    return o^


def report(scores: String) raises:
    # per task: best choice by log p (acc) and by log p / bytes (acc_norm); lambada: greedy acc and ppl over word tokens
    var cur_t = -1
    var cur_i = -1
    var best = List[Float64](length=TASKS, fill=0)
    var bestn = List[Float64](length=TASKS, fill=0)
    var right = List[Int](length=TASKS, fill=0)
    var rightn = List[Int](length=TASKS, fill=0)
    var items = List[Int](length=TASKS, fill=0)
    var bl: Float64 = -1e300
    var bn: Float64 = -1e300
    var bg = False
    var bgn = False
    var lam_lp: Float64 = 0
    var lam_tok = 0
    var lam_ok = 0
    var lam_n = 0

    def close(t: Int, mut right: List[Int], mut rightn: List[Int], mut items: List[Int], bg: Bool, bgn: Bool):
        if t >= 0 and t < 3:
            right[t] += Int(bg)
            rightn[t] += Int(bgn)
            items[t] += 1

    for l in lines(scores):
        var f = l.split(" ")
        var t = Int(String(f[0]))
        var it = Int(String(f[1]))
        var gold = Int(String(f[3])) == 1
        var ncont = Int(String(f[4]))
        var nby = Int(String(f[5]))
        var lp = Float64(String(f[6]))
        if t == 3:
            lam_lp += lp
            lam_tok += ncont
            lam_ok += Int(String(f[7]))
            lam_n += 1
            continue
        if t != cur_t or it != cur_i:
            close(cur_t, right, rightn, items, bg, bgn)
            cur_t = t
            cur_i = it
            bl = -1e300
            bn = -1e300
        if lp > bl:
            bl = lp
            bg = gold
        if lp / Float64(max(nby, 1)) > bn:
            bn = lp / Float64(max(nby, 1))
            bgn = gold
    close(cur_t, right, rightn, items, bg, bgn)
    for t in range(3):
        print(task_name(t), "n", items[t], "acc", Float64(right[t]) / Float64(max(items[t], 1)), "acc_norm", Float64(rightn[t]) / Float64(max(items[t], 1)))
    print("lambada n", lam_n, "acc", Float64(lam_ok) / Float64(max(lam_n, 1)), "ppl_per_token", exp(-lam_lp / Float64(max(lam_tok, 1))))


def answer_of(text: String) -> String:
    var k = text.rfind("</think>\n")
    var s = String(text[byte = k + 9 :]) if k >= 0 else text
    var e = s.find("<|im_end|>")
    var t = String(s[byte=0:e]) if e >= 0 else s
    return String(t.strip())


def gbuild(tokp: String, test: String, tools: Bool, dst: String) raises:
    var tk = Tokenizer(tokp)
    var q = List[Int32]()
    var rows = gsm_rows(test)
    q.append(Int32(len(rows)))
    for s in ["<|im_end|>", "<tool_call>", "</tool_call>"]:
        q.append(Int32(tk.encode(s)[0]))
    for s in ["\n<|im_start|>user\n<tool_response>\n", "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"]:
        var ids = tk.encode(s)
        q.append(Int32(len(ids)))
        for i in ids:
            q.append(Int32(i))
    for i in range(len(rows)):
        var ids = tk.encode(sys_turn(tools) + "<|im_start|>user\n" + rows[i][0] + "<|im_end|>\n<|im_start|>assistant\n<think>\n")
        q.append(Int32(i))
        q.append(Int32(len(ids)))
        for x in ids:
            q.append(Int32(x))
    var f = open(dst, "w")
    f.write_bytes(le32(q))
    f.close()
    print("benchprep gbuild:", len(rows), "prompts, tools", tools, "->", dst)


def unhex(h: String) -> String:
    var o = List[UInt8]()
    var b = h.as_bytes()
    for i in range(0, len(b) - 1, 2):
        var x = 0
        for k in range(2):
            var c = Int(b[i + k])
            x = x * 16 + (c - 48 if c <= 57 else c - 87)
        o.append(UInt8(x))
    return String(unsafe_from_utf8=Span(o))


def greport(test: String, gen: String) raises:
    var rows = gsm_rows(test)
    var n = 0
    var em = 0
    var calls = 0
    var good = 0
    for l in lines(gen):
        var f = l.split(" ")
        var it = Int(String(f[0]))
        calls += Int(String(f[1]))
        good += Int(String(f[2]))
        var txt = unhex(String(f[3])) if len(f) > 3 else String("")
        if same_number(answer_of(txt), rows[it][2]):
            em += 1
        n += 1
    print("gsm8k n", n, "exact_match", Float64(em) / Float64(max(n, 1)), "tool_calls", calls, "valid", Float64(good) / Float64(max(calls, 1)))


def gtest(test: String) raises:
    var rows = gsm_rows(test)
    var notes = 0
    var hit = 0
    var em = 0
    for r in rows:
        var s = r[1]
        var at = 0
        while True:
            var i = s.find("<<", at)
            if i < 0:
                break
            var e = s.find(">>", i)
            var body = String(s[byte = i + 2 : e])
            var eq = body.rfind("=")
            var c = calc(String(body[byte=0:eq]))
            notes += 1
            if c[0] and same_number(String(body[byte = eq + 1 :]), String(c[1])):
                hit += 1
            at = e + 2
        if same_number(answer_of("steps\n</think>\n" + r[2] + "<|im_end|>"), r[2]):
            em += 1
    var cr = Float64(hit) / Float64(notes)
    print("gtest calc", hit, "of", notes, cr, "extraction", em, "of", len(rows))
    if cr < 0.98 or em != len(rows):
        raise Error("FAIL gtest: calc " + String(cr) + " extraction " + String(em) + "/" + String(len(rows)))
    print("PASS gtest")


def main() raises:
    var a = argv()
    if String(a[1]) == "build":
        build(String(a[2]), String(a[3]), Int(String(a[4])), String(a[5]))
    elif String(a[1]) == "report":
        report(String(a[3]))
    elif String(a[1]) == "gbuild":
        gbuild(String(a[2]), String(a[3]), Int(String(a[4])) != 0, String(a[5]))
    elif String(a[1]) == "greport":
        greport(String(a[2]), String(a[3]))
    elif String(a[1]) == "gtest":
        gtest(String(a[2]))
    else:
        raise Error("FAIL mode: build | report")
