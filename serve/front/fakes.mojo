"""Test doubles for the HTTP front: `FakeText` (byte-level tokenizer) and `FakeEngine` (scripted events).

They prove the module, not the front: a real tokenizer and a real engine child are the boss's verification.
`Probe` is how a test thread reads what the dispatcher-owned `FakeEngine` saw (cancels, submits).
"""
from api import (
    DetokLike, TextLike, EngineLike, GenRequest, Ev, ENG_IDLE, ENG_BUSY, ENG_DEAD, EV_TOKEN, EV_DONE, EV_ERROR, EV_DEAD
)
from json import Json
from std.atomic import Atomic, Ordering
from std.ffi import external_call
from std.memory import alloc, Layout

comptime FAKE_BOS: Int32 = 1
comptime FAKE_EOS: Int32 = 2
comptime _BASE: Int32 = 3  # byte b is token b + 3

comptime P_SUBMITS = 0
comptime P_CANCELS = 1
comptime P_LAST_CANCEL = 2
comptime P_LAST_PROMPT_LEN = 3
comptime P_LAST_N = 4


struct Probe(Movable):
    """A few counters on the heap, shared by address, read and written atomically."""

    var p: Pointer[Int32, MutUntrackedOrigin]

    def __init__(out self):
        self.p = alloc(Layout[Int32](count=8)).unsafe_leak()
        for i in range(8):
            self.p.unsafe_offset(i).unsafe_write(Int32(0))

    def addr(self) -> Int:
        return Int(self.p)

    def get(self, i: Int) -> Int:
        return Int(Atomic[Int32].load[ordering=Ordering.ACQUIRE](self.p.unsafe_offset(i)))

    def __deinit__(deinit self):
        self.p.unsafe_free()


def _probe_set(addr: Int, i: Int, v: Int):
    var p = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)
    Atomic[Int32].store[ordering=Ordering.RELEASE](p.unsafe_offset(i), Int32(v))


def _probe_add(addr: Int, i: Int):
    var p = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)
    _ = Atomic[Int32].fetch_add(p.unsafe_offset(i), Int32(1))


# ---- text ---------------------------------------------------------------------


def _complete_len(b: Span[UInt8, _]) -> Int:
    """Length of the longest prefix of b that does not end inside a UTF-8 sequence."""
    var n = len(b)
    var back = 1
    while back <= 3 and back <= n:
        var c = b[n - back]
        if (c & 0xC0) != 0x80:
            var need = 1
            if (c & 0xE0) == 0xC0:
                need = 2
            elif (c & 0xF0) == 0xE0:
                need = 3
            elif (c & 0xF8) == 0xF0:
                need = 4
            return n if need <= back else n - back
        back += 1
    return n


struct FakeDetok(DetokLike):
    var held: List[UInt8]

    def __init__(out self):
        self.held = List[UInt8]()

    def push(mut self, id: Int32) -> String:
        if id >= _BASE and id < _BASE + 256:
            self.held.append(UInt8(Int(id - _BASE)))
        var k = _complete_len(Span(self.held))
        var out = String(unsafe_from_utf8=Span(self.held)[0:k])
        var rest = List[UInt8](Span(self.held)[k:])
        self.held = rest^
        return out^

    def flush(mut self) -> String:
        var out = String(unsafe_from_utf8=Span(self.held))
        self.held = List[UInt8]()
        return out^


struct FakeText(TextLike):
    comptime D = FakeDetok

    var xml: Bool
    var fail_template: Bool

    def __init__(out self, xml: Bool = True, fail_template: Bool = False):
        self.xml = xml
        self.fail_template = fail_template

    def encode(self, s: String, add_special: Bool) raises -> List[Int32]:
        var out = List[Int32]()
        if add_special:
            out.append(FAKE_BOS)
        for b in s.as_bytes():
            out.append(Int32(Int(b)) + _BASE)
        return out^

    def decode(self, ids: Span[Int32, _]) -> String:
        var b = List[UInt8]()
        for id in ids:
            if id >= _BASE and id < _BASE + 256:
                b.append(UInt8(Int(id - _BASE)))
        return String(unsafe_from_utf8=Span(b))

    def apply_chat_template(self, messages: Json, tools: Json, kwargs: Json) raises -> String:
        if self.fail_template:
            raise Error("template: boom")
        var out = String()
        if not tools.is_null():
            out += "<tools>" + tools.dumps() + "</tools>\n"
        for m in messages.items():
            out += "<|" + m.get("role").str() + "|>" + m.get("content").str()
            var tc = m.get("tool_calls")
            if not tc.is_null():
                out += tc.dumps()
            out += "\n"
        if kwargs.get("enable_thinking").kind() == 1 and kwargs.get("enable_thinking").int() == 0:
            out += "<nothink>"
        return out + "<|assistant|>\n"

    def tool_xml(self) -> Bool:
        return self.xml

    def stop_ids(self) -> List[Int32]:
        return [FAKE_EOS]

    def detok(self) -> FakeDetok:
        return FakeDetok()


# ---- engine -------------------------------------------------------------------

comptime M_NORMAL = 0
comptime M_ERR_BEFORE = 1  # an error line, no token
comptime M_ERR_AFTER = 2  # two tokens, then an error line
comptime M_NO_TERMINAL = 3  # two tokens, then the engine is idle with the request unfinished
comptime M_SLOW = 4  # one token per poll (10 ms) until n or a cancel
comptime M_DEAD_MID = 5  # two tokens, then the child dies
comptime M_DEAD_IDLE = 6  # dead before any request


struct FakeEngine(EngineLike):
    var mode: Int
    var script: List[Int32]  # the tokens a normal request answers with
    var st: Int
    var reason: String
    var probe: Int  # address of a Probe, 0: none
    var pending_id: Int  # request being answered, 0: none
    var sent: Int  # tokens already sent for it
    var n: Int
    var cancelled: Bool
    var stage: Int  # 0 start, 1 mid, 2 finished (modes that stop early)

    def __init__(out self, mode: Int = M_NORMAL, var script: List[Int32] = List[Int32](), probe: Int = 0):
        self.mode = mode
        self.script = script^
        self.st = ENG_DEAD if mode == M_DEAD_IDLE else ENG_IDLE
        self.reason = "exit code 3" if mode == M_DEAD_IDLE else ""
        self.probe = probe
        self.pending_id = 0
        self.sent = 0
        self.n = 0
        self.cancelled = False
        self.stage = 0

    def submit(mut self, req: GenRequest) raises:
        if self.st != ENG_IDLE and self.st != ENG_BUSY:
            raise Error("engine is " + self.state_name())
        if self.probe != 0:
            _probe_add(self.probe, P_SUBMITS)
            _probe_set(self.probe, P_LAST_PROMPT_LEN, len(req.prompt))
            _probe_set(self.probe, P_LAST_N, req.n)
        self.pending_id = req.id
        self.sent = 0
        self.n = req.n
        self.cancelled = False
        self.stage = 0
        self.st = ENG_BUSY

    def cancel(mut self, id: Int) -> Bool:
        if self.probe != 0:
            _probe_add(self.probe, P_CANCELS)
            _probe_set(self.probe, P_LAST_CANCEL, id)
        if id == self.pending_id:
            self.cancelled = True
            return True
        return False

    def _done(self, finish: String) -> Ev:
        var j = Json.object()
        j.set("id", Json.of(self.pending_id))
        j.set("done", Json.of(True))
        j.set("n", Json.of(self.sent))
        j.set("prefill_s", Json.of(Float64(0.5)))
        j.set("decode_s", Json.of(Float64(0.25)))
        j.set("tok_s", Json.of(Float64(4.0)))
        j.set("cached", Json.of(0))
        j.set("prefill_rows", Json.of(7))
        j.set("finish", Json.of(finish))
        return Ev(EV_DONE, self.pending_id, 0, j.dumps())

    def poll(mut self, mut out: List[Ev], timeout_ms: Int) raises -> Int:
        var before = len(out)
        if self.pending_id == 0:
            _ = external_call["usleep", Int32](Int32(min(timeout_ms, 5) * 1000))
            return 0
        var id = self.pending_id
        if self.mode == M_ERR_BEFORE:
            out.append(Ev(EV_ERROR, id, 0, "prompt rejected"))
            self._finish()
        elif self.mode == M_SLOW:
            _ = external_call["usleep", Int32](Int32(10000))
            if self.cancelled:
                out.append(self._done("cancelled"))
                self._finish()
            elif self.sent >= self.n:
                out.append(self._done("length"))
                self._finish()
            else:
                out.append(Ev(EV_TOKEN, id, Int32(Int(_BASE) + 97 + self.sent % 26), ""))
                self.sent += 1
        else:
            var k = len(self.script)
            if self.mode == M_ERR_AFTER or self.mode == M_NO_TERMINAL or self.mode == M_DEAD_MID:
                k = min(k, 2)
            for i in range(k):
                out.append(Ev(EV_TOKEN, id, self.script[i], ""))
            self.sent = k
            if self.mode == M_ERR_AFTER:
                out.append(Ev(EV_ERROR, id, 0, "boom"))
                self._finish()
            elif self.mode == M_NO_TERMINAL:
                self._finish()  # idle again, nothing said
            elif self.mode == M_DEAD_MID:
                self.st = ENG_DEAD
                self.reason = "killed by signal 9"
                out.append(Ev(EV_DEAD, 0, 0, self.reason))
                self.pending_id = 0
            else:
                out.append(self._done("length"))
                self._finish()
        return len(out) - before

    def _finish(mut self):
        self.pending_id = 0
        self.st = ENG_IDLE

    def state(self) -> Int:
        return self.st

    def state_name(self) -> String:
        if self.st == ENG_IDLE:
            return "idle"
        if self.st == ENG_BUSY:
            return "busy"
        if self.st == ENG_DEAD:
            return "dead"
        return "starting"

    def dead_reason(self) -> String:
        return self.reason

    def ready_info(self) -> Json:
        var j = Json.object()
        j.set("ready", Json.of(True))
        j.set("tmax", Json.of(16384))
        j.set("mrows", Json.of(4))
        j.set("kmax", Json.of(8))
        j.set("spec_k", Json.of(0))
        j.set("kv", Json.of("f32"))
        j.set("pack", Json.of("fake-pack"))
        return j^
