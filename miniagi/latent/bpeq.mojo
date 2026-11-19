"""bpeq: a real 8k byte-level BPE cut from a Qwen tokenizer.json: vocab AND merges, so llama.cpp (pre-type qwen2)
tokenizes exactly as we do. bpe8k re-spelled dropped tokens greedily, which no BPE engine reproduces.

    bpeq cut SRC.json ORDER.vocab V OUT.json   keep the most frequent tokens of ORDER.vocab (bpe8k's "SRCID HEX" lines,
                                               count order) closed under their merge parents, + 256 bytes + specials = V
    bpeq encode TOK.json CORPUS.txt OUT.u16    corpus -> uint16 ids (lines with their newline)
    bpeq decode TOK.json IN.u16 OUT.txt        ids -> bytes (round-trip gate: cmp with CORPUS)
    bpeq vocab TOK.json OUT.vocab              the trainer's vocab file: line r = id 256 + r as "ID HEXBYTES" (bpb, decode)

Ids: 0..255 the byte tokens in byte order, then kept tokens in count order, then the specials, then <|reserved_k|> up to V.
Merges: every source merge (in source rank order) whose parts and result are all kept. Pre-tokenizer, normalizer and decoder
are copied from SRC verbatim.
"""
from std.sys import argv
from std.collections import Dict
from tokenizers import Tokenizer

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
    print("bpeq cut: kept", len(kept), "of top", lo, "candidates (closure), bytes 256, specials", NSP,
          "reserved", V - base, "merges", len(merges), "V", V, "->", dst)


def main() raises:
    var a = argv()
    var mode = String(a[1])
    if mode == "cut":
        cut(String(a[2]), String(a[3]), Int(String(a[4])), String(a[5]))
        return
    var tk = Tokenizer(String(a[2]))
    if mode == "encode":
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
        raise Error("FAIL mode: cut | encode | decode")
