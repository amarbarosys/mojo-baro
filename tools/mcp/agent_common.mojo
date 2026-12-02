"""agent_common: pieces shared by web-mcp and hercule-mcp (newline JSON-RPC replies, text results, percent coding, a
character-aware cut, and an HTTP client that sends headers and reads Content-Length and chunked bodies).
Build: mojo build tools/mcp/web_mcp.mojo -I . -I face -I tools/mcp -o .work/agent/web-mcp"""
from std.ffi import external_call
from json import Json, parse as json_parse
from net import tcp_connect
from imkit.window import readable

comptime SUPPORTED = ["2024-11-05", "2025-03-26", "2025-06-18"]


def reply(id: Json, result: Json):
    var o = Json.object()
    o.set("jsonrpc", Json.of(String("2.0")))
    o.set("id", id)
    o.set("result", result)
    print(o.dumps())


def fail(id: Json, code: Int, msg: String):
    var e = Json.object()
    e.set("code", Json.of(code))
    e.set("message", Json.of(msg))
    var o = Json.object()
    o.set("jsonrpc", Json.of(String("2.0")))
    o.set("id", id)
    o.set("error", e)
    print(o.dumps())


def text_result(text: String, is_error: Bool) -> Json:
    var item = Json.object()
    item.set("type", Json.of(String("text")))
    item.set("text", Json.of(text))
    var content = Json.array()
    content.push(item)
    var r = Json.object()
    r.set("content", content)
    r.set("isError", Json.of(is_error))
    return r^


def initialize_result(m: Json, name: String, version: String) raises -> Json:
    var r = Json.object()
    var want = m.get("params").text("protocolVersion", "")
    var ver = String("2025-06-18")
    var sup = materialize[SUPPORTED]()
    for i in range(len(sup)):
        if want == sup[i]:
            ver = want
    r.set("protocolVersion", Json.of(ver))
    var caps = Json.object()
    caps.set("tools", Json.object())
    r.set("capabilities", caps)
    var info = Json.object()
    info.set("name", Json.of(name))
    info.set("version", Json.of(version))
    r.set("serverInfo", info)
    return r^


def tool_def(name: String, desc: String, props: String, req: String) raises -> Json:
    return json_parse('{"name":"' + name + '","description":"' + desc + '","inputSchema":{"type":"object","properties":{' + props + '},"required":[' + req + ']}}')


def hexval(c: Int) -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    return -1


def url_encode(s: String) -> String:
    var out = List[UInt8]()
    var digits = "0123456789ABCDEF".as_bytes()
    for b in s.as_bytes():
        var c = Int(b)
        var keep = (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 45 or c == 46 or c == 95 or c == 126
        if keep:
            out.append(b)
        elif c == 32:
            out.append(43)
        else:
            out.append(37)
            out.append(digits[c >> 4])
            out.append(digits[c & 15])
    return String(unsafe_from_utf8=Span(out))


def url_decode(s: String) -> String:
    var out = List[UInt8]()
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c == 37 and i + 2 < n and hexval(Int(b[i + 1])) >= 0 and hexval(Int(b[i + 2])) >= 0:
            out.append(UInt8(hexval(Int(b[i + 1])) * 16 + hexval(Int(b[i + 2]))))
            i += 3
        else:
            out.append(b[i])
            i += 1
    return String(unsafe_from_utf8=Span(out))


def char_count(s: String) -> Int:
    var n = 0
    for b in s.as_bytes():
        if (Int(b) & 0xC0) != 0x80:
            n += 1
    return n


def char_slice(s: String, start: Int, count: Int) -> String:
    """Characters [start, start+count) of s (UTF-8 aware); the cut never splits a character."""
    var b = s.as_bytes()
    var n = len(b)
    var ci = 0
    var from_b = n
    var to_b = n
    var i = 0
    while i < n:
        if (Int(b[i]) & 0xC0) != 0x80:
            if ci == start:
                from_b = i
            if ci == start + count:
                to_b = i
                break
            ci += 1
        i += 1
    if from_b >= to_b:
        return String("")
    return String(s[byte=from_b:to_b])


struct HttpReply(Copyable, Movable):
    var status: Int
    var body: String
    var why: String

    def __init__(out self, status: Int, var body: String, var why: String):
        self.status, self.body, self.why = status, body^, why^


def _lower(s: String) -> String:
    var out = List[UInt8]()
    for b in s.as_bytes():
        out.append(b + 32 if (Int(b) >= 65 and Int(b) <= 90) else b)
    return String(unsafe_from_utf8=Span(out))


def _dechunk(raw: Span[UInt8, _]) -> List[UInt8]:
    var out = List[UInt8]()
    var n = len(raw)
    var i = 0
    while i < n:
        var size = 0
        var seen = False
        while i < n and hexval(Int(raw[i])) >= 0:
            size = size * 16 + hexval(Int(raw[i]))
            seen = True
            i += 1
        while i < n and raw[i] != 10:
            i += 1
        i += 1
        if not seen or size == 0:
            break
        var e = min(i + size, n)
        out.extend(raw[i:e])
        i = e + 2
    return out^


def http_request(host: String, port: Int, method: String, path: String, headers: String, body: String, timeout_ms: Int) raises -> HttpReply:
    """One request over a fresh connection (HTTP/1.1, Connection: close). `headers` is a block of `Name: value\\r\\n`
    lines. status 0 means no reply, named in `why`."""
    var fd = tcp_connect(host, port)
    if fd < 0:
        return HttpReply(0, String(""), String("connection refused"))
    var req = (
        method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\nAccept: application/json\r\n" + headers
        + "Content-Length: " + String(body.byte_length()) + "\r\n\r\n" + body
    )
    var sent = Int(external_call["send", Int](fd, req.unsafe_ptr(), UInt(req.byte_length()), Int32(0x4000)))
    if sent != req.byte_length():
        _ = external_call["close", Int32](fd)
        return HttpReply(0, String(""), String("send failed"))
    var raw = List[UInt8]()
    var buf = List[UInt8](length=16384, fill=0)
    var why = String("")
    while True:
        if not readable(Int(fd), timeout_ms):
            why = "timeout"
            break
        var n = Int(external_call["recv", Int](fd, buf.unsafe_ptr(), UInt(16384), Int32(0)))
        if n <= 0:
            break
        raw.extend(Span(buf)[:n])
    _ = external_call["close", Int32](fd)
    var sep = -1
    for i in range(len(raw) - 3):
        if raw[i] == 13 and raw[i + 1] == 10 and raw[i + 2] == 13 and raw[i + 3] == 10:
            sep = i
            break
    if sep < 12:
        return HttpReply(0, String(""), why if why else String("no HTTP reply"))
    var head = _lower(String(unsafe_from_utf8=Span(raw)[:sep]))
    var status = 0
    try:
        status = Int(String(head[byte=9:12]))
    except:
        return HttpReply(0, String(""), String("bad status line"))
    var payload = Span(raw)[sep + 4:]
    if head.find("transfer-encoding: chunked") >= 0:
        var d = _dechunk(payload)
        return HttpReply(status, String(unsafe_from_utf8=Span(d)), why)
    return HttpReply(status, String(unsafe_from_utf8=payload), why)
