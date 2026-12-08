"""wikitext: plain article text from a MediaWiki XML dump (stdin, decompressed) for the byte / BPE training corpus.

    lbzip2 -dc enwiki-pages-articles.xml.bz2 | wikitext OUT.txt MAXBYTES

Main-namespace, non-redirect pages only; whole bodies with templates {{...}}, tables {|...|}, refs, tags, headings,
file/category links and bold/italic quotes removed, [[a|b]] -> b. One article per paragraph block, articles
separated by a blank line. Stops after MAXBYTES of output. The page loop follows newera tools/wikinet.mojo.
"""
from std.sys import argv

comptime CHUNK = 1 << 26


def unescape(s: String) -> String:
    if s.find("&") < 0:
        return s
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#039;", "'").replace("&nbsp;", " ").replace("&amp;", "&")


def plain(body: String) -> String:
    """Article wikitext -> prose lines; newline runs collapse to one paragraph break."""
    var out = String()
    var depth = 0
    var i = 0
    var b = body.as_bytes()
    var n = len(b)
    var run = 0
    while i < n:
        var c = b[i]
        var special = c == 123 or c == 125 or c == 60 or c == 91 or c == 39 or c == 10 or c == 61 or c == 124
        if not special:
            i += 1
            continue
        if depth == 0 and i > run:
            out += String(body[byte = run:i])
        if i + 1 < n and c == 123 and (b[i + 1] == 123 or b[i + 1] == 124):  # {{ template or {| table
            depth += 1
            i += 2
        elif i + 1 < n and depth > 0 and ((c == 125 and b[i + 1] == 125) or (c == 124 and b[i + 1] == 125)):
            depth -= 1
            i += 2
        elif depth > 0:
            i += 1
        elif c == 60:
            var gt = body.find(">", i)
            if gt < 0:
                break
            var tag = String(body[byte = i : gt + 1])
            if (tag.startswith("<ref") or tag.startswith("<math") or tag.startswith("<gallery")) and not tag.endswith("/>"):
                var nm = "</ref>" if tag.startswith("<ref") else ("</math>" if tag.startswith("<math") else "</gallery>")
                var close = body.find(nm, gt)
                i = close + nm.byte_length() if close >= 0 else gt + 1
            elif tag.startswith("<!--"):
                var close = body.find("-->", i)
                i = close + 3 if close >= 0 else n
            else:
                i = gt + 1
        elif i + 1 < n and c == 91 and b[i + 1] == 91:
            var end = body.find("]]", i)
            if end < 0:
                break
            var t = String(body[byte = i + 2 : end])
            if not (t.startswith("File:") or t.startswith("Image:") or t.startswith("Category:")):
                var bar = t.rfind("|")
                out += String(t[byte = bar + 1:]) if bar >= 0 else t
            i = end + 2
        elif c == 39 and i + 1 < n and b[i + 1] == 39:
            while i < n and b[i] == 39:
                i += 1
        elif c == 61 and (i == 0 or b[i - 1] == 10):  # == heading == line: dropped
            var nl = body.find("\n", i)
            i = nl if nl >= 0 else n
        elif c == 10:
            if out.byte_length() > 0 and not out.endswith("\n"):
                out += "\n"
            i += 1
        else:
            out += String(body[byte = i : i + 1])
            i += 1
        run = i
    if depth == 0 and run < n:
        out += String(body[byte = run:n])
    var keep = String()
    for line in out.split("\n"):  # list bullets, leftover table rows and very short fragments go
        var s = String(line).strip()
        if s.byte_length() >= 40 and not s.startswith("*") and not s.startswith("#") and not s.startswith("|") and not s.startswith("!"):
            keep += String(s) + "\n"
    return keep^


def main() raises:
    var a = argv()
    if len(a) < 3:
        raise Error("usage: wikitext OUT.txt MAXBYTES  (dump XML on stdin)")
    var cap = Int(String(a[2]))
    var fo = open(String(a[1]), "w")
    var f = open("/dev/stdin", "r")
    var buf = List[UInt8]()
    var wrote = 0
    var pages = 0
    while wrote < cap:
        var chunk = f.read_bytes(CHUNK)
        var eof = len(chunk) == 0
        buf.extend(chunk^)
        var xml = String(StringSlice(unsafe_from_utf8=Span(buf)))  # pages are cut at ASCII tags: codepoint-safe
        var at = xml.find("<page>")
        var keep = max(0, len(buf) - 16) if at < 0 else at
        while at >= 0 and wrote < cap:
            var end = xml.find("</page>", at)
            if end < 0:
                keep = at
                break
            keep = end
            var ns = xml.find("<ns>", at)
            var r = xml.find("<redirect title=\"", at)
            var tx = xml.find("<text", at)
            if ns >= 0 and ns < end and String(xml[byte = ns + 4 : ns + 6]) == "0<" and not (r >= 0 and r < end) and tx >= 0 and tx < end:
                var gt = xml.find(">", tx)
                var close = xml.find("</text>", gt)
                if close > gt and close < end:
                    var t = plain(unescape(String(xml[byte = gt + 1 : close])))
                    if t.byte_length() > 200:
                        fo.write(t, "\n")
                        wrote += t.byte_length() + 1
                        pages += 1
            at = xml.find("<page>", end)
            if at < 0:
                keep = end
        if eof:
            break
        var rest = List[UInt8](buf[keep:])
        buf = rest^
    fo.close()
    print("wikitext pages", pages, "bytes", wrote)
