"""Exact-match scorer for bench/fusion/eval.sh.

  fusion-score DIR TASK K VOTE   -> prints "n<TAB>correct<TAB>acc"

DIR/gold.tsv holds idx<TAB>gold. The answer of item idx is read from DIR/idx.0.txt, or with VOTE=1 the
majority over DIR/idx.0..K-1.txt (ties go to the lowest member). Extraction: the text after the last
"Answer:"; gsm8k takes the first number there (commas, $ dropped), else the last number in the text;
arc takes the first letter A-E there. A missing answer is wrong.
Self-test: fusion-score --self-test.
"""
from std.sys import argv, exit


def read_text(path: String) -> String:
    try:
        with open(path, "r") as f:
            return f.read()
    except:
        return ""


def is_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


def num_at(b: Span[UInt8, _], start: Int) -> String:
    var out = String("")
    var i = start
    var seen = False
    while i < len(b):
        var c = b[i]
        if is_digit(c) or (c == 46 and seen and i + 1 < len(b) and is_digit(b[i + 1])) or (c == 45 and not seen):
            out += chr(Int(c))
            seen = seen or is_digit(c)
        elif c == 44 and seen:
            pass
        elif seen:
            break
        i += 1
    return out if seen else String("")


def last_answer_pos(b: Span[UInt8, _]) -> Int:
    var key = "Answer:".as_bytes()
    var best = -1
    for i in range(len(b) - len(key) + 1):
        var ok = True
        for j in range(len(key)):
            if b[i + j] != key[j]:
                ok = False
                break
        if ok:
            best = i + len(key)
    return best


def extract(text: String, task: String) -> String:
    var b = text.as_bytes()
    var p = last_answer_pos(b)
    if task == "arc":
        if p < 0:
            return ""
        for i in range(p, len(b)):
            if b[i] >= 65 and b[i] <= 69:
                return chr(Int(b[i]))
            if b[i] != 32 and b[i] != 42 and b[i] != 40:
                return ""
        return ""
    if p >= 0:
        var n = num_at(b, p)
        if n != "":
            return n
    var last = String("")
    var i = 0
    while i < len(b):
        if is_digit(b[i]):
            var s = i
            if s > 0 and b[s - 1] == 45:
                s -= 1
            last = num_at(b, s)
            while i < len(b) and (is_digit(b[i]) or b[i] == 44 or b[i] == 46):
                i += 1
        i += 1
    return last


def same(a: String, gold: String, task: String) -> Bool:
    if a == "":
        return False
    if task == "arc":
        return a == gold
    try:
        return abs(atof(a) - atof(gold)) < 1e-6
    except:
        return False


def self_test() -> Int:
    var bad = 0
    var cases: List[String] = ["so 9 * 2 = 18\nAnswer: $18", "Answer: 1,250.", "the total is 42", "Answer: **C**", "Answer: -3.5 units", "no answer here"]
    var tasks: List[String] = ["gsm8k", "gsm8k", "gsm8k", "arc", "gsm8k", "arc"]
    var want: List[String] = ["18", "1250", "42", "C", "-3.5", ""]
    for i in range(len(cases)):
        var got = extract(cases[i], tasks[i])
        if got != want[i]:
            print("FAIL self-test case", i, "got", got, "want", want[i])
            bad += 1
    if not same("1250", "1250", "gsm8k") or same("12", "1250", "gsm8k") or same("", "3", "gsm8k"):
        print("FAIL self-test compare")
        bad += 1
    return bad


def main() raises:
    var a = argv()
    if len(a) == 2 and a[1] == "--self-test":
        var bad = self_test()
        if bad > 0:
            exit(1)
        print("PASS fusion-score self-test")
        return
    if len(a) != 5:
        print("FAIL usage: fusion-score DIR TASK K VOTE")
        exit(1)
    var dir = String(a[1])
    var task = String(a[2])
    var k = atol(a[3])
    var vote = a[4] == "1"
    var n = 0
    var correct = 0
    for line in read_text(dir + "/gold.tsv").splitlines():
        var f = line.split("\t")
        if len(f) < 2:
            continue
        var idx = String(f[0])
        var gold = String(f[1]).strip()
        var ans = extract(read_text(dir + "/" + idx + ".0.txt"), task)
        if vote:
            var cands = List[String]()
            for j in range(k):
                cands.append(extract(read_text(dir + "/" + idx + "." + String(j) + ".txt"), task))
            var best = 0
            for j in range(k):
                if cands[j] == "":
                    continue
                var c = 0
                var cb = 0
                for q in range(k):
                    if same(cands[q], cands[j], task) or cands[q] == cands[j]:
                        c += 1
                    if cands[best] != "" and (same(cands[q], cands[best], task) or cands[q] == cands[best]):
                        cb += 1
                if c > cb or cands[best] == "":
                    best = j
            ans = cands[best]
        n += 1
        if same(ans, String(gold), task):
            correct += 1
    if n == 0:
        print("FAIL score: no items in", dir)
        exit(1)
    print(String(n) + "\t" + String(correct) + "\t" + String(Float64(correct) / Float64(n)))
