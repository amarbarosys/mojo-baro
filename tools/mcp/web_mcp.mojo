"""Web-mcp: MCP server on stdio (newline-delimited JSON-RPC 2.0) with two tools for agent mode, web_search and web_fetch.
Both go through crawl4ai (POST /md, f=fit): a search is a results page fetched through it, then read into entries.
Env: BARO_CRAWL4AI (default http://127.0.0.1:11235), BARO_CRAWL4AI_TOKEN or CRAWL4AI_API_TOKEN (bearer; never printed).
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
    var md = crawl_md(url, "fit")
    if String(md.strip()).byte_length() == 0:
        md = crawl_md(url, "raw")
    if String(md.strip()).byte_length() == 0:
        raise Error("crawl4ai returned no text for " + url)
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
