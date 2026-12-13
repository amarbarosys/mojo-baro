"""Host glue between the grammar engine (grammar/) and the decode loop
(serve/window.mojo, serve/engine.mojo): loads the vocab/trie once per
process (lazily, on the first request that carries a schema, so every
existing BARO_SERVE=0 one-shot run and every request that never sets
response_format pays nothing), compiles a response_format schema into a
Matcher per request, and tracks the `</think>` reasoning boundary so
reasoning tokens are never fed to the matcher
(grammar/test_reasoning_boundary.mojo's own contract).

briefs/2026-09-16-json-enforcement-lane.md items 1-2. Grammar requests run
with speculation and the megakernel off (serve/engine.mojo); the masked
kernel covers temperature > 0 and masked greedy at temperature <= 0.
"""
from std.memory import ArcPointer
from grammar.automaton import Automaton, Bitset, step_byte, resolve_epsilon
from grammar.json_value import parse_json_bytes, JKindString
from grammar.json_schema import compile_root_schema
from grammar.regex import compile_regex_to_rule
from grammar.vocab import Vocab, load_vocab
from grammar.trie import TokenTrie, build_trie
from grammar.matcher import Matcher


struct GrammarRuntime(Copyable, Movable):
    var vocab: ArcPointer[Vocab]
    var trie: ArcPointer[TokenTrie]
    var vocab_size: Int

    def __init__(out self, pack_dir: String) raises:
        var v = load_vocab(pack_dir)
        self.vocab_size = v.vocab_size
        var t = build_trie(v)
        self.vocab = ArcPointer(v^)
        self.trie = ArcPointer(t^)


def _owned_bytes(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8]()
    for i in range(len(b)):
        out.append(b[i])
    return out^


def compile_schema_matcher(rt: GrammarRuntime, schema_json: String) raises -> Matcher:
    var doc = parse_json_bytes(_owned_bytes(schema_json))
    var a = Automaton()
    _ = compile_root_schema(a, doc)
    return Matcher(a^, rt.trie, rt.vocab)


def compile_tool_matcher(rt: GrammarRuntime, pattern: String) raises -> Matcher:
    # Tool-name constraint (briefs/2026-11-07-ailab-tools-and-cast.md item 1):
    # main.rs sends the regex for the text after `<tool_call>` up to the end
    # of the name (`\s*<function=(hold|turn)>`). release=True: the matcher
    # governs only that prefix; the token that completes it may carry more
    # bytes, and the arguments after it stay free.
    var a = Automaton()
    a.start_rule = compile_regex_to_rule(a, pattern, "tool_name")
    return Matcher(a^, rt.trie, rt.vocab, release=True)


def compile_regex_matcher(rt: GrammarRuntime, pattern: String) raises -> Matcher:
    # Whole-reply constraint (request field `regex`): unlike compile_tool_matcher the matcher is not released at
    # termination, so the reply ends at the pattern's first accepting state like a schema reply does. A pattern
    # no token can start is refused here, by name, instead of drawing from an empty mask.
    var a = Automaton()
    a.start_rule = compile_regex_to_rule(a, pattern, "reply_regex")
    var m = Matcher(a^, rt.trie, rt.vocab)
    var mask = Bitset(rt.vocab_size)
    m.fill_mask(mask)
    if not m.is_terminated() and mask.count() == 0:
        raise Error("no token can start a match of this pattern")
    return m^


def tool_open_observe(mut buf: List[UInt8], tok_bytes: List[UInt8]) -> Bool:
    # The same substring scan as reasoning_boundary_observe, for the
    # tool-call opening; the special <tool_call> token decodes to its own
    # text in the pack vocab, so one scan covers the special id and a
    # spelled-out opening.
    return _needle_observe(buf, tok_bytes, "<tool_call>")


def reasoning_boundary_observe(mut buf: List[UInt8], tok_bytes: List[UInt8]) -> Bool:
    # Appends tok_bytes to buf and reports whether "</think>" has now been
    # seen anywhere in it (a token's decoded bytes are not guaranteed to
    # align with the tag -- BPE can split or merge it with neighbors -- so
    # this is a substring scan, not a tail check). Once True the caller
    # stops calling this; buf is cleared here so a model that reasons for
    # thousands of tokens does not grow buf without bound before the
    # boundary, and so nothing lingers after it.
    return _needle_observe(buf, tok_bytes, "</think>")


def _needle_observe(mut buf: List[UInt8], tok_bytes: List[UInt8], needle: String) -> Bool:
    var nb = needle.as_bytes()
    for i in range(len(tok_bytes)):
        buf.append(tok_bytes[i])
    var n = len(nb)
    var found = False
    if len(buf) >= n:
        var limit = len(buf) - n
        for start in range(limit + 1):
            var ok = True
            for i in range(n):
                if buf[start + i] != nb[i]:
                    ok = False
                    break
            if ok:
                found = True
                break
    if found:
        buf = List[UInt8]()
        return True
    # Bound growth: only the trailing n-1 bytes can ever complete a future
    # match, so once buf is comfortably larger than that, drop the front.
    if len(buf) > 4 * n:
        var trimmed = List[UInt8]()
        var start2 = len(buf) - (n - 1)
        for j in range(start2, len(buf)):
            trimmed.append(buf[j])
        buf = trimmed^
    return False


# llama.cpp's tool-call grammar (llama-server /v1/chat/completions with `tools`, build 3057bb66c, peg-native): lazy,
# trigger `<tool_call>\n` anywhere in the generated text, then `root ::= tool-call | tool-calls` with
# `tool-calls ::= (tool-call? space)+`, EOG tokens legal only when the grammar is complete. The text it constrains is
# regular, so it is one regex (flat tools whose properties are all required strings). docs: .work/ev/a2/grammar.md in
# the mojo-ablate lane. Bytes >= 0x80 are not UTF-8-validated (llama decodes code points); raw control bytes are barred.
comptime _SP = r"( |\n{1,2}[ \t]{0,20})?"
comptime _TRIGGER = "<tool_call>\n"


def _put(mut o: List[UInt8], s: String):
    for b in s.as_bytes():
        o.append(b)


def _lit(s: String) raises -> String:
    var o = List[UInt8]()
    for b in s.as_bytes():
        if b == 92 or b == 46 or b == 94 or b == 36 or b == 124 or b == 63 or b == 42 or b == 43 or b == 40 or b == 41 or b == 91 or b == 93 or b == 123 or b == 125:
            o.append(92)
        o.append(b)
    return String(from_utf8=Span(o))


def _json_string_re() raises -> String:
    # "(char)*" with char ::= [^"\\\x7F\x00-\x1F] | \\ (["\\bfnrt] | u [0-9a-fA-F]{4})
    var o = List[UInt8]()
    _put(o, "\"([^\"\\\\")
    o.append(0)
    o.append(45)
    o.append(31)
    o.append(127)
    _put(o, "]|\\\\([\"\\\\bfnrt]|u[0-9a-fA-F]{4}))*\"")
    return String(from_utf8=Span(o))


def llama_tool_regex(tools_json: String, mutant: Int = 0) raises -> String:
    var doc = parse_json_bytes(_owned_bytes(tools_json))
    if doc.root < 0 or not doc.pool[doc.root].is_array() or len(doc.pool[doc.root].arr) == 0:
        raise Error("tool_grammar: want a non-empty tools array")
    var str_re = _json_string_re()
    var alts = String("")
    for ti in range(len(doc.pool[doc.root].arr)):
        var fnode = doc.get_field(doc.pool[doc.root].arr[ti], "function")
        var ni = doc.get_field(fnode, "name")
        var pi = doc.get_field(fnode, "parameters")
        var props = doc.get_field(pi, "properties")
        var req = doc.get_field(pi, "required")
        if ni < 0 or props < 0 or req < 0 or doc.pool[ni].kind != JKindString:
            raise Error("tool_grammar: tool " + String(ti) + " needs function.name, parameters.properties and parameters.required")
        var kvs = String("")
        for k in range(len(doc.pool[props].obj_keys)):
            var key = doc.pool[props].obj_keys[k]
            var ty = doc.get_field(doc.pool[props].obj_vals[k], "type")
            if ty < 0 or doc.pool[ty].s != "string":
                raise Error("tool_grammar: property " + key + " is not a string (only flat string properties are modelled)")
            var is_req = False
            for r in doc.pool[req].arr:
                if doc.pool[r].s == key:
                    is_req = True
            if not is_req:
                raise Error("tool_grammar: property " + key + " is optional (only all-required objects are modelled)")
            if k > 0:
                kvs += "," + _SP
            kvs += "\"" + _lit(key) + "\"" + _SP + ":" + _SP + str_re
        if len(doc.pool[props].obj_keys) == 0:
            raise Error("tool_grammar: tool " + String(ti) + " has no properties")
        if ti > 0:
            alts += "|"
        alts += "\\{" + _SP + "\"name\"" + _SP + ":" + _SP + "\"" + _lit(doc.pool[ni].s) + "\"" + _SP + "," + _SP
        alts += "\"arguments\"" + _SP + ":" + _SP + "\\{" + _SP + kvs + _SP + "\\}" + _SP + "\\}"
    var tc = String("<tool_call>\\n") + _SP + "(" + alts + ")(" + _SP + "," + _SP + "(" + alts + "))*" + _SP
    if mutant != 1:
        tc += "</tool_call>"
    return "((" + tc + ")?" + _SP + ")+"


def compile_llama_tool_matcher(rt: GrammarRuntime, tools_json: String, mutant: Int = 0) raises -> Matcher:
    var a = Automaton()
    a.start_rule = compile_regex_to_rule(a, llama_tool_regex(tools_json, mutant), "llama_tool_calls")
    return Matcher(a^, rt.trie, rt.vocab)


def _feed(mut m: Matcher, bs: List[UInt8], lo: Int, hi: Int, keep: Bool) -> Bool:
    # Steps bytes bs[lo:hi] through the matcher; state is restored on a refusal, and after a success unless keep.
    var r = m.ms.cur_rule
    var s = m.ms.cur_state
    var st = m.ms.call_stack.copy()
    var t = m.ms.terminated
    var ok = True
    for i in range(lo, hi):
        if not step_byte(m.automaton, m.ms, bs[i]):
            ok = False
            break
        resolve_epsilon(m.automaton, m.ms)
    if not (ok and keep):
        m.ms.cur_rule = r
        m.ms.cur_state = s
        m.ms.call_stack = st^
        m.ms.terminated = t
    return ok


def tool_trigger_feed(mut buf: List[UInt8], mut m: Matcher, tok: Int) -> Bool:
    # llama's lazy trigger: the generated text (special tokens by their text) holds `<tool_call>\n` now. True once it
    # does; the matcher has then been fed from the start of that match to the end of this token.
    var v = m.vocab
    for b in v[].token_bytes[tok]:
        buf.append(b)
    var nd = String(_TRIGGER)
    var nb = nd.as_bytes()
    var n = len(nb)
    if len(buf) >= n:
        for start in range(len(buf) - n + 1):
            var ok = True
            for i in range(n):
                if buf[start + i] != nb[i]:
                    ok = False
                    break
            if ok:
                if not _feed(m, buf, start, len(buf), True):
                    m.rejected += 1
                buf = List[UInt8]()
                return True
    if len(buf) > n - 1:
        var tail = List[UInt8]()
        for j in range(len(buf) - (n - 1), len(buf)):
            tail.append(buf[j])
        buf = tail^
    return False


def tool_fill_mask(mut m: Matcher, mut mask: Bitset):
    # The trie holds the ordinary tokens only; llama also offers special tokens by their text, and EOG when complete.
    m.fill_mask(mask)
    var v = m.vocab
    for tid in range(v[].vocab_size):
        if v[].is_special[tid] and tid != v[].eos_id and len(v[].token_bytes[tid]) > 0:
            if _feed(m, v[].token_bytes[tid], 0, len(v[].token_bytes[tid]), False):
                mask.set_bit(tid)
    if v[].eos_id >= 0 and m.ms.terminated:
        mask.set_bit(v[].eos_id)


def tool_accept(mut m: Matcher, tok: Int) -> Bool:
    var v = m.vocab
    if tok == v[].eos_id:
        return m.ms.terminated
    if len(v[].token_bytes[tok]) == 0 or not _feed(m, v[].token_bytes[tok], 0, len(v[].token_bytes[tok]), True):
        m.rejected += 1
        return False
    return True
