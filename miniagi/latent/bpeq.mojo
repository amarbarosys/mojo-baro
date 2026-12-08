"""bpeq: a real 8k byte-level BPE cut from a Qwen tokenizer.json: vocab AND merges, so llama.cpp (pre-type qwen2)
tokenizes exactly as we do. bpe8k re-spelled dropped tokens greedily, which no BPE engine reproduces.

    bpeq cut SRC.json ORDER.vocab V OUT.json   keep the most frequent tokens of ORDER.vocab (bpe8k's "SRCID HEX" lines,
                                               count order) closed under their merge parents, + 256 bytes + specials = V
    bpeq train SRC.json TEXT.txt V OUT.json    own byte-level BPE on TEXT with SRC's pre-tokenizer: 256 bytes + learned
                                               tokens + specials = V, same id layout as cut (2026-11-20 tokenizer test).
                                               V may be a list "8192,16384": one training, OUT's "{V}" names each size
                                               (the smaller vocabulary is a merge prefix of the larger one). V <= 65536.
    bpeq train SRC.json TEXT.txt V OUT.json SRC2.json T
                                               two stages (SuperBPE idea): SRC's splits until the vocabulary has T ids,
                                               then the text is cut by SRC2's splits (pre-type superbpe: digit groups only,
                                               so pieces span spaces), each piece is encoded with the merges so far, and
                                               training goes on over the pieces; a stage-2 token is at most BPEQ_XMAX
                                               bytes (24). Sizes >= T are written with SRC2's pre-tokenizer.
    bpeq prep OUT.txt HOLD SRC.txt:BYTES ...   training sample: about BYTES of every SRC in 1 MiB pieces spread evenly over
                                               the file minus its last HOLD bytes (the held-out tail), whole lines only;
                                               drops lines >= 32 bytes already taken (any source; SRC.txt:BYTES:dup keeps
                                               them: row-template sources) and lines that hold an NFC-unsafe code point
                                               or bad UTF-8 (nfc_table.mojo): the sample is NFC
    bpeq count TOK.json FILE ...               per file: "FILE bytes ids bytes/id" (the sweep's score, no output files)
    bpeq encode TOK.json CORPUS.txt OUT.u16    corpus -> uint16 ids (lines with their newline)
    bpeq decode TOK.json IN.u16 OUT.txt        ids -> bytes (round-trip gate: cmp with CORPUS)
    bpeq vocab TOK.json OUT.vocab              the trainer's vocab file: line r = id 256 + r as "ID HEXBYTES" (bpb, decode)

Ids: 0..255 the byte tokens in byte order, then kept tokens in count order, then the specials, then <|reserved_k|> up to V.
Merges: every source merge (in source rank order) whose parts and result are all kept. Pre-tokenizer, normalizer and decoder
are copied from SRC verbatim.
"""
from std.sys import argv
from std.collections import Dict
from std.os import getenv
from std.os.path import getsize
from tokenizers import Tokenizer
from nfc_table import NFC_UNSAFE

comptime NSP = 9
comptime RESV = 16  # <|reserved_k|> slots kept free for later specials


def specials() -> List[String]:
    return ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


def esc(s: String) -> String:
    var o = String()
    for cp in s.codepoints():
        var c = Int(cp.to_u32())
        if c == 34:
            o += "\\\""
        elif c == 92:
            o += "\\\\"
        elif c < 32:
            comptime H = "0123456789abcdef"
            o += "\\u00" + H[byte = c >> 4] + H[byte = c & 15]
        else:
            o += String(cp)
    return o^


def span_of(t: String, key: String) raises -> String:
    """The raw JSON value after the first top-level-looking `"key":` (object, array, string, null), strings skipped."""
    var k = t.find("\"" + key + "\":")
    if k < 0:
        return "null"
    var b = t.as_bytes()
    var i = k + key.byte_length() + 3
    while Int(b[i]) == 32:
        i += 1
    if Int(b[i]) != ord("{") and Int(b[i]) != ord("["):
        var e = i
        while Int(b[e]) != ord(",") and Int(b[e]) != ord("}"):
            e += 1
        return String(t[byte=i:e])
    var d = 0
    var j = i
    var instr = False
    while True:
        var c = Int(b[j])
        if instr:
            if c == ord("\\"):
                j += 1
            elif c == ord("\""):
                instr = False
        elif c == ord("\""):
            instr = True
        elif c == ord("{") or c == ord("["):
            d += 1
        elif c == ord("}") or c == ord("]"):
            d -= 1
            if d == 0:
                return String(t[byte = i : j + 1])
        j += 1


def cut(src: String, order: String, V: Int, dst: String) raises:
    var tk = Tokenizer(src)
    var nt = len(tk.tokens)
    var par = Dict[Int, Int]()  # merged id -> (left << 32 | right), lowest rank
    var prk = Dict[Int, Int]()
    for e in tk.ranks.items():
        var rk = e.value >> 32
        var m = e.value & 0xFFFFFFFF
        if m not in prk or rk < prk[m]:
            prk[m] = rk
            par[m] = e.key
    var isbyte = List[Bool](length=nt, fill=False)
    for b in range(256):
        isbyte[tk.bid[b]] = True
    var cand = List[Int]()
    for line in open(order, "r").read().split("\n"):
        if line.byte_length() > 0:
            cand.append(Int(String(line.split(" ")[0])))
    var room = V - 256 - NSP - RESV

    def closure(k: Int, cand: List[Int], par: Dict[Int, Int], isbyte: List[Bool], nt: Int) raises -> List[Int]:
        var inn = List[Bool](length=nt, fill=False)
        var outl = List[Int]()
        var stack = List[Int]()
        for i in range(k):
            stack.append(cand[i])
            while len(stack) > 0:
                var t = stack[len(stack) - 1]
                if inn[t] or isbyte[t]:
                    _ = stack.pop()
                    continue
                if t not in par:  # no merge makes it (a pre-merged added token): unreachable by BPE, skip
                    inn[t] = True
                    _ = stack.pop()
                    continue
                var l = par[t] >> 32
                var r = par[t] & 0xFFFFFFFF
                if not (inn[l] or isbyte[l]):
                    stack.append(l)
                    continue
                if not (inn[r] or isbyte[r]):
                    stack.append(r)
                    continue
                inn[t] = True
                outl.append(t)
                _ = stack.pop()
        return outl^

    var lo = 0
    var hi = len(cand)
    while lo < hi:  # largest k whose closure fits
        var mid = (lo + hi + 1) // 2
        if len(closure(mid, cand, par, isbyte, nt)) <= room:
            lo = mid
        else:
            hi = mid - 1
    var kept = closure(lo, cand, par, isbyte, nt)
    var nid = Dict[Int, Int]()
    var names = List[String]()
    for b in range(256):
        nid[tk.bid[b]] = b
        names.append(tk.bstr[b])
    for t in kept:
        nid[t] = len(names)
        names.append(tk.tokens[t])
    var byr = Dict[Int, String]()  # source rank -> "left right": iterated in rank order below
    var maxr = 0
    for e in tk.ranks.items():
        var l = e.key >> 32
        var r = e.key & 0xFFFFFFFF
        var m = e.value & 0xFFFFFFFF
        if l in nid and r in nid and m in nid:
            byr[e.value >> 32] = esc(tk.tokens[l]) + " " + esc(tk.tokens[r])
            maxr = max(maxr, e.value >> 32)
    var merges = List[String]()
    for rk in range(maxr + 1):
        if rk in byr:
            merges.append(byr[rk])
    var base = write_tok(src, names, merges, V, dst)
    print("bpeq cut: kept", len(kept), "of top", lo, "candidates (closure), bytes 256, specials", NSP,
          "reserved", V - base, "merges", len(merges), "V", V, "->", dst)


def write_tok(src: String, names: List[String], merges: List[String], V: Int, dst: String) raises -> Int:
    """Writes tokenizer.json: vocab names (id = index), the specials and reserved slots after them up to V, merges
    ("left right", escaped, rank order); normalizer, pre-tokenizer, post-processor and decoder copied from src.
    Returns the id after the specials."""
    var text = open(src, "r").read()
    var o = String('{"version":"1.0","truncation":null,"padding":null,"added_tokens":[')
    var nsp = 0
    for s in specials():
        if nsp > 0:
            o += ","
        o += '{"id":' + String(len(names) + nsp) + ',"content":"' + esc(s) + '","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}'
        nsp += 1
    var base = len(names) + nsp
    for k in range(base, V):
        o += ',{"id":' + String(k) + ',"content":"<|reserved_' + String(k - base) + '|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}'
    o += '],"normalizer":' + span_of(text, "normalizer") + ',"pre_tokenizer":' + span_of(text, "pre_tokenizer")
    o += ',"post_processor":' + span_of(text, "post_processor") + ',"decoder":' + span_of(text, "decoder")
    o += ',"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{'
    for i in range(len(names)):
        if i > 0:
            o += ","
        o += '"' + esc(names[i]) + '":' + String(i)
    o += '},"merges":['
    for i in range(len(merges)):
        if i > 0:
            o += ","
        o += '"' + merges[i] + '"'
    o += "]}}\n"
    var f = open(dst, "w")
    f.write(o)
    f.close()
    return base


def hup(mut h: List[Int], var i: Int):
    while i > 0 and h[(i - 1) // 2] < h[i]:
        h.swap_elements((i - 1) // 2, i)
        i = (i - 1) // 2


def hpop(mut h: List[Int]) -> Int:
    var top = h[0]
    var last = h.pop()
    if len(h) > 0:
        h[0] = last
        var i = 0
        while True:
            var m = i
            for c in range(2 * i + 1, min(2 * i + 3, len(h))):
                if h[c] > h[m]:
                    m = c
            if m == i:
                break
            h.swap_elements(m, i)
            i = m
    return top


def index(words: List[List[Int]], wc: List[Int], mut pc: Dict[Int, Int], mut where: Dict[Int, List[Int]], mut h: List[Int]) raises:
    """Pair counts, the words holding each pair, and the heap, from scratch."""
    pc = Dict[Int, Int]()
    where = Dict[Int, List[Int]]()
    h = List[Int]()
    for w in range(len(words)):
        for i in range(len(words[w]) - 1):
            var p = words[w][i] << 16 | words[w][i + 1]
            pc[p] = pc.get(p, 0) + wc[w]
            if p not in where:
                where[p] = List[Int]()
            where[p].append(w)
    for e in pc.items():
        h.append(e.value << 32 | e.key)
        hup(h, len(h) - 1)


def train(src: String, txt: String, vs: List[Int], dst: String, src2: String = "", t2: Int = 0) raises:
    """Byte-level BPE trained on txt, pre-tokenized by src's splits, specials cut out first. Pair key
    a << 16 | b (ids < 65536); heap entry count << 32 | pair, stale entries skipped on pop. A merge updates only the
    pairs next to the positions it joins (line-long stage-2 pieces stay cheap); the merge order equals a full recount.
    vs ascending: the tokenizer of every size is written when the vocabulary reaches it (dst with {V} replaced).
    src2 / t2: the second stage of the module text."""
    var tk = Tokenizer(src)
    var two = src2 != ""
    var tk2 = Tokenizer(src2 if two else src)
    var cnt = Dict[String, Int]()
    var ucnt = Dict[String, Int]()  # stage-2 pieces
    var sp = specials()
    var nb = 0
    for line in open(txt, "r").read().split("\n"):
        var segs: List[String] = [String(line) + "\n"]
        for s in sp:
            var nx = List[String]()
            for g in segs:
                for q in g.split(s):
                    nx.append(String(q))
            segs = nx^
        for g in segs:
            if g.byte_length() == 0:
                continue
            nb += g.byte_length()
            var ws: List[String] = [g]
            for spl in tk.splits:
                var nx = List[String]()
                for w in ws:
                    nx.extend(spl.split_keep(w))
                ws = nx^
            for w in ws:
                cnt[w] = cnt.get(w, 0) + 1
            if two:
                var us: List[String] = [g]
                for spl in tk2.splits:
                    var nx = List[String]()
                    for u in us:
                        nx.extend(spl.split_keep(u))
                    us = nx^
                for u in us:
                    ucnt[u] = ucnt.get(u, 0) + 1
    var words = List[List[Int]]()
    var wc = List[Int]()
    for e in cnt.items():
        var ids = List[Int]()
        for x in e.key.as_bytes():
            ids.append(Int(x))
        words.append(ids^)
        wc.append(e.value)
    var pc = Dict[Int, Int]()
    var where = Dict[Int, List[Int]]()
    var h = List[Int]()
    index(words, wc, pc, where, h)
    var names = List[String]()
    var nid = Dict[String, Int]()
    var ln = List[Int]()  # token length in bytes
    for b in range(256):
        names.append(tk.bstr[b])
        nid[tk.bstr[b]] = b
        ln.append(1)
    var merges = List[String]()
    var vi = 0
    var want = vs[len(vs) - 1] - NSP - RESV
    var stamp = List[Int](length=len(words), fill=-1)
    var stage2 = False
    var xmax = Int(getenv("BPEQ_XMAX", "24"))
    while len(names) < want:
        if two and not stage2 and len(names) >= t2 - NSP - RESV:
            stage2 = True
            var tmp = dst.replace("{V}", "stage1")
            _ = write_tok(src2, names, merges, len(names) + NSP, tmp)
            var te = Tokenizer(tmp)
            words = List[List[Int]]()
            wc = List[Int]()
            for e in ucnt.items():
                words.append(te.encode(e.key))
                wc.append(e.value)
            index(words, wc, pc, where, h)
            stamp = List[Int](length=len(words), fill=-1)
            print("bpeq train: stage 2 at", len(names), "tokens,", len(ucnt), "distinct pieces, xmax", xmax)
        if len(h) == 0:
            break
        var top = hpop(h)
        var p = top & ((1 << 32) - 1)
        if pc.get(p, 0) != top >> 32 or top >> 32 == 0:
            continue
        var a = p >> 16
        var b = p & 65535
        if stage2 and ln[a] + ln[b] > xmax:
            continue
        var nm = names[a] + names[b]
        var m = nid.get(nm, -1)
        if m < 0:  # two merge paths can spell one token: the later merge reuses its id
            m = len(names)
            names.append(nm)
            nid[nm] = m
            ln.append(ln[a] + ln[b])
        merges.append(esc(names[a]) + " " + esc(names[b]))
        var k = len(merges)
        var touched = Dict[Int, Bool]()
        for w in where.pop(p):
            if stamp[w] == k:
                continue
            stamp[w] = k
            var c = wc[w]
            var n = len(words[w])
            var ns = List[Int](capacity=n)
            var fresh = List[Int]()  # positions in ns of the tokens this merge made
            var rm = -1  # last pair index of the old word already taken out
            var i = 0
            while i < n:
                if i + 1 < n and words[w][i] == a and words[w][i + 1] == b:
                    for j in range(max(i - 1, rm + 1), min(i + 2, n - 1)):
                        var q = words[w][j] << 16 | words[w][j + 1]
                        pc[q] = pc[q] - c
                        touched[q] = True
                    rm = min(i + 1, n - 2)
                    fresh.append(len(ns))
                    ns.append(m)
                    i += 2
                else:
                    ns.append(words[w][i])
                    i += 1
            var ad = -1  # last pair index of the new word already added
            for j0 in fresh:
                for j in range(max(j0 - 1, ad + 1), min(j0 + 1, len(ns) - 1)):
                    var q = ns[j] << 16 | ns[j + 1]
                    pc[q] = pc.get(q, 0) + c
                    touched[q] = True
                    if q not in where:
                        where[q] = List[Int]()
                    where[q].append(w)
                ad = min(j0, len(ns) - 2)
            words[w] = ns^
        for q in touched.keys():
            var v = pc.get(q, 0)
            if v > 0:
                h.append(v << 32 | q)
                hup(h, len(h) - 1)
        if len(names) == vs[vi] - NSP - RESV:
            var out = dst.replace("{V}", String(vs[vi]))
            var base = write_tok(src2 if stage2 else src, names, merges, vs[vi], out)
            print("bpeq train:", nb, "bytes,", len(cnt), "distinct words, tokens", len(names), "merges", len(merges), "specials", NSP,
                  "reserved", vs[vi] - base, "V", vs[vi], "->", out)
            vi += 1
    if vi != len(vs):
        raise Error("FAIL train: only " + String(len(names)) + " tokens of " + String(want) + " (text too small)")


def prep(dst: String, hold: Int, specs: List[String]) raises:
    """The training sample (see the module text). Prints one line per source and a total."""
    comptime CH = 1 << 20
    var tb = NFC_UNSAFE.as_bytes()
    var rng = List[Int]()
    for i in range(0, len(tb), 6):
        var v = 0
        for k in range(6):
            var c = Int(tb[i + k])
            v = v * 16 + (c - 48 if c < 58 else c - 87)
        rng.append(v)
    var seen = Dict[Int, Bool]()
    var dedup = getenv("BPEQ_NODEDUP") == ""  # the dedupe A/B arm only
    var f = open(dst, "w")
    var tot = 0
    for sp in specs:
        var keep = sp.endswith(":dup")  # a template source: its repeated lines are the row format, kept
        var spec = String(sp[byte = 0 : sp.byte_length() - 4]) if keep else sp.copy()
        var cut = spec.rfind(":")
        var path = String(spec[byte=0:cut])
        var want = Int(String(spec[byte = cut + 1 :]))
        var usable = getsize(path) - hold
        if usable <= 0:
            raise Error("FAIL prep: " + path + " is not larger than the held-out tail")
        var n = max(1, min((want + CH - 1) // CH, (usable + CH - 1) // CH))
        var kept = 0
        var dup = 0
        var bad = 0
        var seenb = 0
        var src = open(path, "r")
        for k in range(n):
            var off = k * usable // n
            _ = src.seek(off)
            var b = src.read_bytes(min(CH, usable - off))
            var i = 0
            if off > 0:  # start after the first line end: the piece before it belongs to a cut line
                while i < len(b) and Int(b[i]) != 10:
                    i += 1
                i += 1
            while i < len(b):
                var e = i
                var hi = False
                var hsh = 0xCBF29CE484222325
                while e < len(b) and Int(b[e]) != 10:
                    hi = hi or Int(b[e]) >= 0x80
                    hsh = ((hsh ^ Int(b[e])) * 0x100000001B3) & 0x7FFFFFFFFFFFFFFF
                    e += 1
                if e >= len(b):
                    break  # cut line at the piece end
                seenb += e + 1 - i
                if hi and not nfc_safe(Span(b)[i:e], rng):
                    bad += e + 1 - i
                elif dedup and not keep and e - i >= 32 and hsh in seen:
                    dup += e + 1 - i
                else:
                    if e - i >= 32:
                        seen[hsh] = True
                    f.write_bytes(Span(b)[i : e + 1])
                    kept += e + 1 - i
                i = e + 1
        src.close()
        tot += kept
        print("prep", path, "want", want, "pieces", n, "read", seenb, "kept", kept, "dup", dup, "nfc_or_utf8", bad)
    f.close()
    print("prep total", tot, "bytes ->", dst)


def nfc_safe(s: Span[UInt8, _], rng: List[Int]) -> Bool:
    """False when s holds a code point of NFC_UNSAFE or is not well-formed UTF-8."""
    var i = 0
    var n = len(s)
    while i < n:
        var c = Int(s[i])
        var m = 1 if c < 0x80 else 2 if c >> 5 == 6 else 3 if c >> 4 == 14 else 4 if c >> 3 == 30 else 0
        if m == 0 or i + m > n:
            return False
        var cp = c if m == 1 else c & (0xFF >> (m + 1))
        for k in range(1, m):
            if Int(s[i + k]) >> 6 != 2:
                return False
            cp = cp << 6 | (Int(s[i + k]) & 63)
        i += m
        if (m == 2 and cp < 0x80) or (m == 3 and (cp < 0x800 or cp >> 11 == 27)) or (m == 4 and (cp < 0x10000 or cp > 0x10FFFF)):
            return False  # overlong, surrogate or out of range
        if cp < 0x300:
            continue
        var lo = 0
        var hi = len(rng) // 2
        while lo < hi:  # first range whose hi >= cp
            var mid = (lo + hi) // 2
            if rng[2 * mid + 1] < cp:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(rng) // 2 and rng[2 * lo] <= cp:
            return False
    return True


def main() raises:
    var a = argv()
    var mode = String(a[1])
    if mode == "cut":
        cut(String(a[2]), String(a[3]), Int(String(a[4])), String(a[5]))
        return
    if mode == "train":
        var vs = List[Int]()
        for v in String(a[4]).split(","):
            vs.append(Int(String(v)))
        var two = len(a) > 7
        train(String(a[2]), String(a[3]), vs, String(a[5]), String(a[6]) if two else "", Int(String(a[7])) if two else 0)
        return
    if mode == "prep":
        var specs = List[String]()
        for k in range(4, len(a)):
            specs.append(String(a[k]))
        prep(String(a[2]), Int(String(a[3])), specs)
        return
    var tk = Tokenizer(String(a[2]))
    if mode == "count":
        for k in range(3, len(a)):
            var n = 0
            var nb = 0
            var pieces = open(String(a[k]), "r").read().split("\n")
            for q in range(len(pieces)):
                var s = String(pieces[q]) + ("\n" if q + 1 < len(pieces) else "")
                nb += s.byte_length()
                n += len(tk.encode(s)) if s.byte_length() > 0 else 0
            print(String(a[k]), nb, n, Float64(nb) / Float64(n))
    elif mode == "encode":
        var ids = List[UInt8]()
        var nb = 0
        var n = 0
        var pieces = open(String(a[3]), "r").read().split("\n")
        for k in range(len(pieces)):  # every piece but the last had a newline; the last is empty when the file ends in one
            var s = String(pieces[k]) + ("\n" if k + 1 < len(pieces) else "")
            if s.byte_length() == 0:
                continue
            nb += s.byte_length()
            for i in tk.encode(s):
                ids.append(UInt8(i & 255))
                ids.append(UInt8(i >> 8))
                n += 1
        var f = open(String(a[4]), "w")
        f.write_bytes(ids)
        f.close()
        print("bpeq encode:", n, "ids,", nb, "bytes,", Float64(nb) / Float64(n), "bytes/id")
    elif mode == "vocab":
        comptime H = "0123456789abcdef"
        var f = open(String(a[3]), "w")
        for i in range(256, len(tk.tokens)):
            var s = tk.decode([i])
            var hx = String()
            for x in s.as_bytes():
                hx += H[byte = Int(x >> 4)] + H[byte = Int(x & 15)]
            f.write(String(i), " ", hx, "\n")
        f.close()
    elif mode == "decode":
        var raw = open(String(a[3]), "r").read_bytes()
        var ids = List[Int]()
        for i in range(0, len(raw), 2):
            ids.append(Int(raw[i]) | Int(raw[i + 1]) << 8)
        var f = open(String(a[4]), "w")
        f.write(tk.decode(ids))
        f.close()
    else:
        raise Error("FAIL mode: cut | train | prep | count | encode | decode | vocab")
