"""benchprep: baro-bench part 1, zero-shot likelihood tasks in lm-eval-harness formats, for run.mojo score=REQ.

    benchprep build TOK.json BENCHDIR S OUT.req    ARC-Easy, ARC-Challenge (test), PIQA (valid), LAMBADA (openai test)
    benchprep report OUT.req SCORES                per task: acc, acc_norm (log p / continuation bytes); LAMBADA acc + ppl

Formats: ARC "Question: Q\\nAnswer:" + " CHOICE"; PIQA "Question: GOAL\\nAnswer:" + " SOL"; LAMBADA text up to the last space
+ " LASTWORD" (one candidate, acc = every word token is the argmax). Context keeps its last tokens when ctx + cont > S + 1.
Request: int32 count, then per candidate task item choice gold nctx ncont nbytes and the nctx + ncont ids.
HellaSwag is out: its repo is DMCA-blocked (WikiHow text).
"""
from std.sys import argv
from std.math import exp
from json import parse
from tokenizers import Tokenizer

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


def main() raises:
    var a = argv()
    if String(a[1]) == "build":
        build(String(a[2]), String(a[3]), Int(String(a[4])), String(a[5]))
    elif String(a[1]) == "report":
        report(String(a[3]))
    else:
        raise Error("FAIL mode: build | report")
