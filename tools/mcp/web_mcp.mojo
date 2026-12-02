"""Web-mcp: MCP server on stdio (newline-delimited JSON-RPC 2.0) with two tools for agent mode, web_search and web_fetch.
Both go through crawl4ai (POST /md, f=fit): a search is a results page fetched through it, then read into entries.
Env: BARO_CRAWL4AI (default http://127.0.0.1:11235), BARO_CRAWL4AI_TOKEN or CRAWL4AI_API_TOKEN (bearer; never printed),
WEB_MCP_DIRECT (comma list of host:port fetched with a plain GET and read as text, because crawl4ai refuses private addresses;
off by default, the eval profile sets it for its page server), WEB_MCP_SKIP (backend names to skip, for tests).
Build: mojo build tools/mcp/web_mcp.mojo -I . -I face -I tools/mcp -o .work/agent/web-mcp"""
from std.os import getenv
from json import Json, parse as json_parse
from stdin import read_line
from agent_common import (
    reply, fail, text_result, initialize_result, tool_def, url_encode, url_decode, char_count, char_slice, http_request,
)

comptime BACKEND_DDG = "https://lite.duckduckgo.com/lite/?q="
comptime BACKEND_BRAVE = "https://search.brave.com/search?q="


struct Hit(Copyable, Movable):
    var title: String
    var url: String
    var snippet: String

    def __init__(out self, var title: String, var url: String, var snippet: String):
        self.title, self.url, self.snippet = title^, url^, snippet^


def tools() raises -> Json:
    var a = Json.array()
    a.push(tool_def(
        "web_search",
        "Search the web. Returns numbered entries with title, url and a snippet, and names the backend that answered. Use it for facts you cannot answer from memory, then call web_fetch on the best url to read the page.",
        '"query":{"type":"string","description":"search words"},"max_results":{"type":"integer","description":"entries to return, 1 to 10, default 6"}',
        '"query"',
    ))
    a.push(tool_def(
        "web_fetch",
        "Fetch one web page (http or https) and return its text as markdown. A long page is cut: the end of the text says at which character it was cut, and calling again with that offset returns the next part.",
        '"url":{"type":"string","description":"http or https address"},"offset":{"type":"integer","description":"first character to return, default 0"},"max_chars":{"type":"integer","description":"characters to return, default 12000"}',
        '"url"',
    ))
    return a^


def crawl_endpoint() raises -> Tuple[String, Int]:
    var s = getenv("BARO_CRAWL4AI", "http://127.0.0.1:11235")
    if s.startswith("http://"):
        var rest = String(s[byte=7:])
        s = rest^
    while s.endswith("/"):
        var cut = String(s[byte=0 : s.byte_length() - 1])
        s = cut^
    var c = s.find(":")
    if c < 0:
        return (String(s), 80)
    return (String(s[byte=0:c]), Int(String(s[byte=c + 1 :])))


def crawl_token() -> String:
    var t = getenv("BARO_CRAWL4AI_TOKEN")
    return t if t.byte_length() > 0 else getenv("CRAWL4AI_API_TOKEN")


def crawl_md(url: String, filter: String) raises -> String:
    """The markdown crawl4ai makes of url. Raises with the reason; the bearer token is never part of any message."""
    var req = Json.object()
    req.set("url", Json.of(url))
    req.set("f", Json.of(filter))
    var ep = crawl_endpoint()
    var headers = String("Content-Type: application/json\r\n")
    var tok = crawl_token()
    if tok.byte_length() > 0:
        headers += "Authorization: Bearer " + tok + "\r\n"
    var r = http_request(ep[0], ep[1], "POST", "/md", headers, req.dumps(), 90000)
    if r.status == 0:
        raise Error("crawl4ai unreachable: " + r.why)
    if r.status == 401:
        raise Error("crawl4ai refused the request (401): set BARO_CRAWL4AI_TOKEN or CRAWL4AI_API_TOKEN")
    if r.status != 200:
        raise Error("crawl4ai answered HTTP " + String(r.status) + ": " + char_slice(r.body, 0, 200))
    var j = json_parse(r.body)
    if j.has("success") and j.get("success").dumps() == "false":
        raise Error("crawl4ai could not fetch the page")
    return j.text("markdown")


def unescape_md(s: String) -> String:
    """Drop the backslash markdown puts before punctuation, and the ** emphasis marks."""
    var out = List[UInt8]()
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c == 92 and i + 1 < n:
            i += 1
            out.append(b[i])
        elif c == 42 and i + 1 < n and Int(b[i + 1]) == 42:
            i += 1
        else:
            out.append(b[i])
        i += 1
    return String(unsafe_from_utf8=Span(out))


def link_end(s: String) -> Int:
    """Byte index of the `)` that closes a markdown link target, skipping `\\)`; -1 when none."""
    var b = s.as_bytes()
    var i = 0
    while i < len(b):
        if Int(b[i]) == 92:
            i += 2
            continue
        if Int(b[i]) == 41:
            return i
        i += 1
    return -1


def cell(line: String) -> String:
    """The text of a table row `|  text  |` or of a plain line, trimmed, markdown escapes removed."""
    var t = String(line.strip())
    if t.startswith("|"):
        var a = String(t[byte=1:])
        t = a^
    if t.endswith("|"):
        var b = String(t[byte=0 : t.byte_length() - 1])
        t = b^
    return unescape_md(String(t.strip()))


def parse_ddg(md: String, limit: Int) raises -> List[Hit]:
    var hits = List[Hit]()
    var lines = md.split("\n")
    var marker = "](https://duckduckgo.com/l/?uddg="
    var i = 0
    while i < len(lines) and len(hits) < limit:
        var ln = String(lines[i])
        var m = ln.find(marker)
        var lb = ln.find("[")
        if m > 0 and lb >= 0 and lb < m:
            var title = cell(String(ln[byte=lb + 1 : m]))
            var rest = String(ln[byte = m + marker.byte_length() :])
            var e = rest.find("&rut=")
            if e < 0:
                e = link_end(rest)
            if e > 0:
                var url = url_decode(unescape_md(String(rest[byte=0:e])))
                var snippet = String("")
                for j in range(i + 1, min(i + 4, len(lines))):
                    var c = cell(String(lines[j]))
                    if c == "" or c == "---":
                        continue
                    if c.find("duckduckgo.com/l/?uddg=") < 0:
                        snippet = c^
                    break
                hits.append(Hit(title^, url^, snippet^))
        i += 1
    return hits^


def brave_entry(head: String) -> Tuple[String, String]:
    """`Site https://host › a › b Title` -> (title, url). The engine shows a breadcrumb, not the address: the url is
    the origin plus the one-word segments of the breadcrumb, an approximation the backend line says so."""
    var h = String(head.strip())
    var p = h.find("http")
    if p < 0:
        return (h^, String(""))
    var tail = String(h[byte=p:])
    var sp = tail.find(" ")
    var origin = String(tail) if sp < 0 else String(tail[byte=0:sp])
    var rest = String("") if sp < 0 else String(tail[byte=sp + 1 :])
    var segs = rest.split("›")
    var path = String("")
    var broken = False
    var title = String(rest.strip())
    if len(segs) > 1:
        for k in range(1, len(segs)):
            var seg = String(String(segs[k]).strip())
            var last = k == len(segs) - 1
            var w = seg.find(" ")
            if last:
                var first = seg.copy() if w < 0 else String(seg[byte=0:w])
                var pathy = False
                for c in first.as_bytes():
                    if c == 95 or c == 45 or c == 46 or c == 40 or (c >= 48 and c <= 57):
                        pathy = True
                if not broken and w > 0 and pathy:
                    path += "/" + first
                    title = String(String(seg[byte = w + 1 :]).strip())
                else:
                    title = seg^
            elif w < 0 and not broken:
                path += "/" + seg
            else:
                broken = True
    return (title^, origin + path)


def parse_brave(md: String, limit: Int) raises -> List[Hit]:
    var hits = List[Hit]()
    var lines = md.split("\n")
    var marker = "](https://search.brave.com/go/v1#"
    var i = 0
    while i < len(lines) and len(hits) < limit:
        var ln = String(lines[i])
        var m = ln.find(marker)
        if ln.startswith("[ ") and m > 0:
            var e = brave_entry(String(ln[byte=2:m]))
            var snippet = String("")
            if i + 1 < len(lines) and not String(lines[i + 1]).startswith("["):
                snippet = cell(String(lines[i + 1]))
            hits.append(Hit(e[0].copy(), e[1].copy(), snippet^))
        i += 1
    return hits^


def is_challenge(md: String) -> Bool:
    return md.find("Verification required") >= 0 or md.find("bots use DuckDuckGo") >= 0 or md.find("Unfortunately, bots") >= 0


def format_hits(backend: String, note: String, hits: List[Hit]) -> String:
    var out = "backend: " + backend + note + "\n"
    for i in range(len(hits)):
        out += String(i + 1) + ". " + hits[i].title + "\n   " + hits[i].url + "\n"
        if hits[i].snippet.byte_length() > 0:
            out += "   " + hits[i].snippet + "\n"
    return out


def search_tool(args: Json) raises -> String:
    var q = String(args.text("query").strip())
    if q.byte_length() == 0:
        raise Error("web_search needs a query")
    var limit = 6
    if args.has("max_results"):
        limit = args.get("max_results").int()
    if limit < 1:
        limit = 1
    if limit > 10:
        limit = 10
    var why = String("")
    var skip = getenv("WEB_MCP_SKIP")
    for b in range(2):
        var name = String("duckduckgo-lite") if b == 0 else String("brave")
        if skip.find(name) >= 0:
            why += name + ": skipped by WEB_MCP_SKIP; "
            continue
        try:
            var md = crawl_md((BACKEND_DDG if b == 0 else BACKEND_BRAVE) + url_encode(q), "fit")
            if is_challenge(md):
                why += name + ": challenge page; "
                continue
            var hits = parse_ddg(md, limit) if b == 0 else parse_brave(md, limit)
            if len(hits) > 0:
                return format_hits(name, "" if b == 0 else " (urls rebuilt from the breadcrumb the engine shows, fetch to confirm)", hits)
            why += name + ": no results; "
        except e:
            why += name + ": " + String(e) + "; "
    raise Error("search backend refused: " + why)


def html_to_text(html: String) -> String:
    """Visible text of a small page: script and style dropped, block tags become line breaks, entities decoded, blanks collapsed."""
    var b = html.as_bytes()
    var low = lower_ascii(html)
    var n = len(b)
    var out = List[UInt8]()
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c == 60:
            var j = i + 1
            while j < n and Int(b[j]) != 62:
                j += 1
            var k = i + 1
            if k < n and Int(b[k]) == 47:
                k += 1
            var s = k
            while k < n and ((Int(b[k]) >= 97 and Int(b[k]) <= 122) or (Int(b[k]) >= 48 and Int(b[k]) <= 57)):
                k += 1
            var tag = String(low[byte=s:k])
            if (tag == "script" or tag == "style") and Int(b[i + 1]) != 47:
                var e = low.find("</" + tag, j)
                var e2 = low.find(">", e) if e >= 0 else -1
                i = (e2 + 1) if e2 >= 0 else n
                continue
            if tag == "td" or tag == "th":
                out.append(32)
                out.append(124)
                out.append(32)
            elif tag == "p" or tag == "div" or tag == "br" or tag == "li" or tag == "tr" or tag == "table" or tag == "ul" or tag == "ol" or tag == "title" or tag == "section" or tag == "article" or tag == "header" or tag == "footer" or tag == "pre" or (tag.byte_length() == 2 and tag.startswith("h")):
                out.append(10)
            else:
                out.append(32)
            i = j + 1
        elif c == 38:
            var rest = String(low[byte=i : min(i + 8, n)])
            if rest.startswith("&amp;"):
                out.append(38)
                i += 5
            elif rest.startswith("&lt;"):
                out.append(60)
                i += 4
            elif rest.startswith("&gt;"):
                out.append(62)
                i += 4
            elif rest.startswith("&quot;"):
                out.append(34)
                i += 6
            elif rest.startswith("&#39;"):
                out.append(39)
                i += 5
            elif rest.startswith("&nbsp;"):
                out.append(32)
                i += 6
            else:
                out.append(38)
                i += 1
        else:
            out.append(b[i])
            i += 1
    var lines = String(unsafe_from_utf8=Span(out)).split("\n")
    var text = String("")
    var blank = True
    for ln in lines:
        var words = String(ln).split()
        var t = String(" ").join(words)
        if t.byte_length() == 0:
            if not blank:
                text += "\n"
            blank = True
        else:
            text += t + "\n"
            blank = False
    return String(text.strip())


def lower_ascii(s: String) -> String:
    var o = List[UInt8]()
    for b in s.as_bytes():
        o.append(b + 32 if (Int(b) >= 65 and Int(b) <= 90) else b)
    return String(unsafe_from_utf8=Span(o))


def direct_target(url: String) raises -> Tuple[String, Int, String]:
    """(host, port, path) of an http url, when its host:port is listed in WEB_MCP_DIRECT (comma list); else host empty.
    Listed hosts are fetched with a plain GET: crawl4ai refuses loopback and private addresses."""
    var listed = getenv("WEB_MCP_DIRECT")
    if listed.byte_length() == 0 or not url.startswith("http://"):
        return (String(""), 0, String(""))
    var rest = String(url[byte=7:])
    var sl = rest.find("/")
    var hostport = String(rest) if sl < 0 else String(rest[byte=0:sl])
    var path = String("/") if sl < 0 else String(rest[byte=sl:])
    var ok = False
    for item in listed.split(","):
        if String(String(item).strip()) == hostport:
            ok = True
    if not ok:
        return (String(""), 0, String(""))
    var c = hostport.find(":")
    if c < 0:
        return (hostport^, 80, path^)
    return (String(hostport[byte=0:c]), Int(String(hostport[byte=c + 1 :])), path^)


def page_text(url: String) raises -> String:
    var d = direct_target(url)
    if d[0].byte_length() == 0:
        var md = crawl_md(url, "fit")
        if String(md.strip()).byte_length() == 0:
            md = crawl_md(url, "raw")
        if String(md.strip()).byte_length() == 0:
            raise Error("crawl4ai returned no text for " + url)
        return md^
    var r = http_request(d[0], d[1], "GET", d[2], "", "", 30000)
    if r.status == 0:
        raise Error("direct fetch failed: " + r.why)
    if r.status != 200:
        raise Error("direct fetch answered HTTP " + String(r.status))
    var text = html_to_text(r.body) if r.body.find("<") >= 0 else r.body.copy()
    if String(text.strip()).byte_length() == 0:
        raise Error("the page has no text: " + url)
    return text^


def fetch_tool(args: Json) raises -> String:
    var url = String(args.text("url").strip())
    var lower = url.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        raise Error("web_fetch takes http or https urls only")
    for c in url.as_bytes():
        if Int(c) < 33 or Int(c) == 127:
            raise Error("web_fetch: the url holds a space or control character")
    var offset = 0
    var max_chars = 12000
    if args.has("offset"):
        offset = args.get("offset").int()
    if args.has("max_chars"):
        max_chars = args.get("max_chars").int()
    if offset < 0:
        offset = 0
    if max_chars < 1:
        max_chars = 1
    if max_chars > 60000:
        max_chars = 60000
    var md = page_text(url)
    var total = char_count(md)
    if offset >= total:
        raise Error("offset " + String(offset) + " is beyond the end: the page text has " + String(total) + " characters")
    var piece = char_slice(md, offset, max_chars)
    var end = offset + char_count(piece)
    if end < total:
        piece += "\n[cut at " + String(end) + " of " + String(total) + " chars; call again with offset=" + String(end) + "]"
    return piece


def call(name: String, args: Json) raises -> String:
    if name == "web_search":
        return search_tool(args)
    if name == "web_fetch":
        return fetch_tool(args)
    raise Error("unknown tool: " + name)


def handle(line: String) raises:
    var m = json_parse(line)
    var method = m.text("method")
    var id = m.get("id")
    if not m.has("id"):
        return
    if method == "initialize":
        reply(id, initialize_result(m, "web-mcp", "0.1.0"))
    elif method == "ping":
        reply(id, Json.object())
    elif method == "tools/list":
        var r = Json.object()
        r.set("tools", tools())
        reply(id, r)
    elif method == "tools/call":
        var p = m.get("params")
        try:
            reply(id, text_result(call(p.text("name"), p.get("arguments")), False))
        except e:
            reply(id, text_result(String(e), True))
    else:
        fail(id, -32601, "method not found: " + method)


def main() raises:
    var eof = False
    while not eof:
        var line = read_line(eof)
        if line.byte_length() == 0:
            continue
        try:
            handle(line)
        except e:
            fail(Json(), -32700, "parse error: " + String(e))
