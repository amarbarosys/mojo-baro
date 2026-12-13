"""xdata: smoke-data helper of cross-family fusion (CPU).

  xdata texts GSM8K_JSONL OUT_DIR N        first N all-ASCII train items: OUT_DIR/prompts.txt (one text per line), items.txt (id per line)
  xdata spans PROMPTS.txt MEMBER.gguf SPEAKER.gguf OUT_DIR
                                           per prompt k: pk.mids (member ids, add_special), pk.sids (speaker ids, no special),
                                           pk.spans (docs/design/xfuse.md 6.4, offsets from prefix decodes)
  xdata show SPANS MIDS SIDS MEMBER.gguf SPEAKER.gguf [N]
                                           first N speaker tokens beside the member row and token the alignment picks
  xdata freq DATA_DIR                      most frequent target token among train rows and among val rows (share)

Text of an item = its worked answer before '####', calculator spans <<...>> dropped, lines joined by one space.
Build: mojo build miniagi/xfuse/xdata.mojo -I miniagi/xfuse -I serve -I . -o .work/xfuse/xdata
"""
from std.sys import argv, exit
from tokenizer import Tokenizer
from std.collections import Dict
from xio import read_spans, read_all, u32_at
from xalign import align
from grammar.json_value import parse_json_bytes


def is_ascii(s: String) -> Bool:
    for b in s.as_bytes():
        if b >= 128:
            return False
    return True


def clean(a: String) raises -> String:
    var cut = a.find("####")
    var s = String(a[byte=0:cut]) if cut >= 0 else a
    var out = String()
    var i = 0
    while i < s.byte_length():
        if i + 1 < s.byte_length() and s.as_bytes()[i] == 60 and s.as_bytes()[i + 1] == 60:
            var e = s.find(">>", i)
            if e < 0:
                raise Error("FAIL texts: unclosed << in an answer")
            i = e + 2
            continue
        var b = s.as_bytes()[i]
        out += " " if b == 10 else chr(Int(b))
        i += 1
    var words = String(out.strip()).split(" ")
    var joined = String()
    for w in words:
        if String(w).byte_length() > 0:
            joined += (" " if joined.byte_length() > 0 else "") + String(w)
    return joined^


def texts(a: List[String]) raises:
    var n = Int(a[4])
    var prompts = String()
    var ids = String()
    var got = 0
    var k = 0
    with open(a[2], "r") as f:
        for line in f.read().split("\n"):
            if got >= n:
                break
            if String(line).byte_length() == 0:
                continue
            var bytes = List[UInt8]()
            for b in String(line).as_bytes():
                bytes.append(b)
            var doc = parse_json_bytes(bytes^)
            var ans = doc.get(doc.get_field(doc.root, "answer")).s
            var t = clean(ans)
            if is_ascii(t) and t.byte_length() > 0:
                prompts += t + "\n"
                ids += "gt" + String(k) + "\n"
                got += 1
            k += 1
    if got < n:
        raise Error("FAIL texts: only " + String(got) + " usable items in " + a[2])
    with open(a[3] + "/prompts.txt", "w") as f:
        f.write(prompts)
    with open(a[3] + "/items.txt", "w") as f:
        f.write(ids)
    print("ok texts", got, "->", a[3])


def offsets(tok: Tokenizer, ids: List[Int]) -> List[Int]:
    var out = List[Int]()
    var pre = List[Int]()
    for id in ids:
        pre.append(id)
        out.append(tok.decode(pre, keep_special=False, strip_space=False).byte_length())
    return out^


def ids_line(ids: List[Int]) -> String:
    var s = String()
    for i in range(len(ids)):
        s += (" " if i > 0 else "") + String(ids[i])
    return s^


def offs_line(tag: String, o: List[Int]) -> String:
    var s = tag
    for x in o:
        s += " " + String(x)
    return s^


def spans(a: List[String]) raises:
    var mt = Tokenizer(a[3])
    var st = Tokenizer(a[4])
    var k = 0
    with open(a[2], "r") as f:
        for line in f.read().split("\n"):
            var t = String(line)
            if t.byte_length() == 0:
                continue
            var mids = mt.encode(t, add_special=True)
            var sids = st.encode(t, add_special=False)
            var mo = offsets(mt, mids)
            var so = offsets(st, sids)
            if mo[len(mo) - 1] != t.byte_length() or so[len(so) - 1] != t.byte_length():
                raise Error("FAIL spans: prompt " + String(k) + " has " + String(t.byte_length()) + " bytes, prefix decodes end at " + String(mo[len(mo) - 1]) + " and " + String(so[len(so) - 1]))
            var base = a[5] + "/p" + String(k)
            with open(base + ".mids", "w") as g:
                g.write(ids_line(mids) + "\n")
            with open(base + ".sids", "w") as g:
                g.write(ids_line(sids) + "\n")
            with open(base + ".spans", "w") as g:
                g.write(offs_line("m", mo) + "\n" + offs_line("s", so) + "\n")
            k += 1
    print("ok spans", k, "prompts ->", a[5])


def parse_ids(path: String) raises -> List[Int]:
    var out = List[Int]()
    with open(path, "r") as f:
        for p in f.read().split(" "):
            var t = String(String(p).strip())
            if t.byte_length() > 0:
                out.append(Int(t))
    return out^


def piece(tok: Tokenizer, id: Int) -> String:
    var one = List[Int]()
    one.append(id)
    return "[" + tok.decode(one, keep_special=True, strip_space=False) + "]"


def show(a: List[String]) raises:
    var sp = read_spans(a[2])
    var mids = parse_ids(a[3])
    var sids = parse_ids(a[4])
    var mt = Tokenizer(a[5])
    var st = Tokenizer(a[6])
    var al = align(sp[0], sp[1])
    var n = Int(a[7]) if len(a) > 7 else 12
    print("speaker token | member row | member token")
    for j in range(min(n, len(al))):
        print("  ", j, piece(st, sids[j]), "|", al[j], "|", piece(mt, mids[al[j]]))
    print("  member rows", len(mids), "speaker tokens", len(sids))


def freq(a: List[String]) raises:
    var tb = read_all(a[2] + "/tgt.i32")
    var splits = List[String]()
    var lens = List[Int]()
    with open(a[2] + "/items.tsv", "r") as f:
        for line in f.read().split("\n"):
            var x = String(line).split("\t")
            if len(x) >= 3:
                splits.append(String(x[1]))
                lens.append(Int(String(x[2])))
    for want in ["train", "val"]:
        var cnt = Dict[Int, Int]()
        var tot = 0
        var pos = 0
        for i in range(len(splits)):
            for _ in range(lens[i]):
                if splits[i] == want:
                    var k = u32_at(tb, 4 * pos)
                    cnt[k] = cnt.get(k, 0) + 1
                    tot += 1
                pos += 1
        var best = -1
        var bc = 0
        for e in cnt.items():
            if e.value > bc:
                bc = e.value
                best = e.key
        print("freq", want, "rows", tot, "top_token", best, "count", bc, "share", Float64(bc) / Float64(max(tot, 1)))


def main() raises:
    var a = List[String]()
    for x in argv():
        a.append(String(x))
    try:
        if len(a) == 5 and a[1] == "texts":
            texts(a)
        elif len(a) == 6 and a[1] == "spans":
            spans(a)
        elif len(a) >= 7 and a[1] == "show":
            show(a)
        elif len(a) == 3 and a[1] == "freq":
            freq(a)
        else:
            print("usage: xdata texts GSM8K_JSONL OUT_DIR N | spans PROMPTS.txt MEMBER.gguf SPEAKER.gguf OUT_DIR")
            exit(2)
    except e:
        var m = String(e)
        print(m if m.startswith("FAIL") else "FAIL xdata: " + m)
        exit(1)
