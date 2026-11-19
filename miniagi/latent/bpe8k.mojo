"""bpe8k: a small byte-fallback BPE vocabulary cut from a byte-level BPE tokenizer.json, and a corpus encoded with it.

    bpe8k vocab TOKENIZER.json SAMPLE.txt V OUT.vocab        top V - 256 multi-byte tokens by count on SAMPLE
    bpe8k encode TOKENIZER.json CORPUS.txt OUT.vocab OUT.u16 corpus -> uint16 ids (little endian)
    bpe8k decode TOKENIZER.json OUT.vocab IN.u16 OUT.txt     ids -> bytes (round-trip gate: cmp with CORPUS)

Ids 0..255 are raw bytes; id 256 + r is the r-th kept token (its source id and bytes on line r of OUT.vocab as
"SRCID HEXBYTES"). A source token outside the kept set is re-spelled greedily by the longest kept tokens (bytes as the last
resort), so every text round-trips exactly and no id is unknown. Lines are encoded one at a time with their newline.
"""
from std.sys import argv
from std.collections import Dict
from tokenizers import Tokenizer


def byte_inv() -> Dict[Int, Int]:
    """GPT-2 byte-level alphabet: codepoint -> byte."""
    var d = Dict[Int, Int]()
    var k = 0
    for b in range(256):
        if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
            d[b] = b
        else:
            d[256 + k] = b
            k += 1
    return d^


def tok_bytes(t: String, inv: Dict[Int, Int]) raises -> List[UInt8]:
    var out = List[UInt8]()
    for cp in t.codepoints():
        out.append(UInt8(inv[Int(cp.to_u32())]))
    return out^


def hexs(b: List[UInt8]) -> String:
    comptime H = "0123456789abcdef"
    var s = String()
    for x in b:
        s += H[byte = Int(x >> 4)] + H[byte = Int(x & 15)]
    return s^


def main() raises:
    var a = argv()
    var mode = String(a[1])
    var tk = Tokenizer(String(a[2]))
    var inv = byte_inv()
    var nt = len(tk.tokens)
    if mode == "vocab":
        var V = Int(String(a[4]))
        var cnt = List[Int](length=nt, fill=0)
        var nb = 0
        var ntok = 0
        for line in open(String(a[3]), "r").read().split("\n"):
            var s = String(line) + "\n"
            nb += s.byte_length()
            for i in tk.encode(s):
                cnt[i] += 1
                ntok += 1
        var order = List[Int]()  # multi-byte tokens by count, ties by id
        for i in range(nt):
            if cnt[i] > 0 and tk.tokens[i].byte_length() > 0 and len(tok_bytes(tk.tokens[i], inv)) >= 2:
                order.append(i)
        var keep = List[Int]()
        var used = List[Bool](length=nt, fill=False)
        for _ in range(min(V - 256, len(order))):  # selection by count; V is small, a partial scan is fine
            var best = -1
            for i in order:
                if not used[i] and (best < 0 or cnt[i] > cnt[best]):
                    best = i
            used[best] = True
            keep.append(best)
        var fo = open(String(a[5]), "w")
        var covered = 0
        for i in keep:
            fo.write(String(i), " ", hexs(tok_bytes(tk.tokens[i], inv)), "\n")
            covered += cnt[i]
        fo.close()
        print("vocab", len(keep) + 256, "sample bytes", nb, "source tokens", ntok, "bytes/token", Float64(nb) / Float64(ntok),
              "kept-token share", Float64(covered) / Float64(ntok))
        return
    if mode == "decode":  # bpe8k decode - OUT.vocab IN.u16 OUT.txt: the exact inverse, for the round-trip gate
        var vb = List[List[UInt8]]()
        for line in open(String(a[3]), "r").read().split("\n"):
            var hx = String(line).split(" ")
            if len(hx) < 2:
                continue
            var h = String(hx[1]).as_bytes()
            var bs = List[UInt8]()
            for j in range(0, len(h), 2):
                var hi = Int(h[j]) - 48 if h[j] < 97 else Int(h[j]) - 87
                var lo = Int(h[j + 1]) - 48 if h[j + 1] < 97 else Int(h[j + 1]) - 87
                bs.append(UInt8(hi * 16 + lo))
            vb.append(bs^)
        var raw = open(String(a[4]), "r").read_bytes()
        var out = List[UInt8]()
        for j in range(0, len(raw), 2):
            var id = Int(raw[j]) + 256 * Int(raw[j + 1])
            if id < 256:
                out.append(UInt8(id))
            else:
                out.extend(vb[id - 256].copy())
        var fo = open(String(a[5]), "w")
        fo.write_bytes(Span(out))
        fo.close()
        return
    if mode != "encode":
        raise Error("FAIL mode: vocab | encode | decode")
    var map = List[Int](length=nt, fill=-1)
    var r = 0
    for line in open(String(a[4]), "r").read().split("\n"):
        if String(line).byte_length() == 0:
            continue
        map[Int(String(String(line).split(" ")[0]))] = 256 + r
        r += 1
    var kd = Dict[String, Int]()  # kept token bytes (hex) -> new id
    var kmax = 1
    for i in range(nt):
        if map[i] >= 0:
            var tb = tok_bytes(tk.tokens[i], inv)
            kd[hexs(tb)] = map[i]
            kmax = max(kmax, len(tb))
    var exp = List[List[Int]]()  # source id -> new ids: itself if kept, else its bytes re-spelled greedily by the longest kept tokens
    for i in range(nt):
        var e = List[Int]()
        if map[i] >= 0:
            e.append(map[i])
        else:
            var tb = tok_bytes(tk.tokens[i], inv)
            var p = 0
            while p < len(tb):
                var got = Int(tb[p])
                var step = 1
                for l in range(min(kmax, len(tb) - p), 1, -1):
                    var key = hexs(List[UInt8](tb[p : p + l]))
                    if key in kd:
                        got = kd[key]
                        step = l
                        break
                e.append(got)
                p += step
        exp.append(e^)
    var f = open(String(a[3]), "r")
    var fo = open(String(a[5]), "w")
    var out = List[UInt8]()
    var nb = 0
    var nout = 0
    var rest = String()
    while True:
        var chunk = f.read_bytes(1 << 24)
        var eof = len(chunk) == 0
        var text = rest + String(StringSlice(unsafe_from_utf8=Span(chunk)))
        var cut = text.rfind("\n") if not eof else text.byte_length() - 1
        if cut < 0:
            rest = text
            if eof:
                break
            continue
        var body = String(text[byte = :cut])  # lines without the final newline; each gets its own back
        rest = String(text[byte = cut + 1 :])
        for line in body.split("\n"):
            var s = String(line) + "\n"
            nb += s.byte_length()
            for i in tk.encode(s):
                for m in exp[i]:
                    out.append(UInt8(m & 255))
                    out.append(UInt8(m >> 8))
                    nout += 1
        fo.write_bytes(Span(out))
        out.clear()
        if eof:
            break
    fo.close()
    print("encoded bytes", nb, "ids", nout, "bytes/id", Float64(nb) / Float64(max(nout, 1)))
