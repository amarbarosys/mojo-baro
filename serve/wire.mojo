"""Words the engine writes on its stdout wire (serve/PROTOCOL.md), as pure functions.

No GPU, no MAX: serve/test_fsm_wire.mojo builds this module on the CPU. One word per
terminal state (docs/state-machines.md, decision 2); the engines call these, they do
not spell the JSON by hand.
"""
from serve_proto import json_key, json_int


def json_escape(s: String) -> String:
    # Quote, backslash and control bytes; everything else (UTF-8 included) passes through.
    var out = List[UInt8]()
    var hex = "0123456789abcdef".as_bytes()
    for b in s.as_bytes():
        if b == 34 or b == 92:
            out.append(92)
            out.append(b)
        elif b == 10:
            out.append(92)
            out.append(110)
        elif b == 13:
            out.append(92)
            out.append(114)
        elif b == 9:
            out.append(92)
            out.append(116)
        elif b < 32:
            for c in "\\u00".as_bytes():
                out.append(c)
            out.append(hex[Int(b >> 4)])
            out.append(hex[Int(b & 15)])
        else:
            out.append(b)
    return String(unsafe_from_utf8=Span[UInt8](out))


def err_line(id: Int, msg: String) -> String:
    return String("{\"id\":") + String(id) + ",\"error\":\"" + json_escape(msg) + "\"}"


def window_exceeded(n_prompt: Int, n_gen: Int, tmax: Int) -> Bool:
    return n_prompt + n_gen > tmax


def window_error(n_prompt: Int, n_gen: Int, tmax: Int) -> String:
    return "prompt+n exceeds TMAX " + String(tmax) + " (prompt " + String(n_prompt) + ", n " + String(n_gen) + ", after prefix extension)"


def line_id(line: String) -> Int:
    # The request id of a control line; 0 when absent, like the ipc ops.
    var i = json_key(line, "id")
    var out = 0
    if i < 0 or not json_int(line, i, out):
        return 0
    return out


def latent_fork_error() -> String:
    return "latent_fork: no checkpoint in the chain"


def latent_resume_error(cid: String) -> String:
    return "latent_resume: unknown latent_id " + cid


# B-M7: one lifecycle tag per sequence of the pair / seqs scheduler, one transition (SeqTag.end), one finish word.
comptime SEQ_QUEUED = 0
comptime SEQ_PREFILL = 1
comptime SEQ_DECODE = 2
comptime SEQ_DONE = 3
comptime FIN_LENGTH = 0
comptime FIN_STOP = 1
comptime FIN_CANCELLED = 2
comptime FIN_ERROR = 3


def finish_word(reason: Int) -> String:
    if reason == FIN_STOP:
        return "stop"
    if reason == FIN_CANCELLED:
        return "cancelled"
    if reason == FIN_ERROR:
        return "error"
    return "length"


@fieldwise_init
struct SeqTag(Copyable, Movable):
    var phase: Int
    var reason: Int  # FIN_*, meaningful once phase == SEQ_DONE (SEQ_DONE with FIN_LENGTH = ran to n)

    def __init__(out self):
        self.phase = SEQ_PREFILL
        self.reason = FIN_LENGTH

    def decoding(mut self):
        if self.phase == SEQ_PREFILL:
            self.phase = SEQ_DECODE

    def end(mut self, reason: Int):
        # The first end wins: a cancel that arrives after a stop, or a stop after an error, changes nothing.
        if self.phase != SEQ_DONE:
            self.phase = SEQ_DONE
            self.reason = reason

    def ended(self) -> Bool:
        return self.phase == SEQ_DONE


struct DoneWords:
    """Extra fields of the done line, one word per terminal state (docs/lanes/2026-11-09-fsm-fixes.md,
    Wire seam). The engine fills the ones it knows and appends json() once, at both done-line sites."""
    var fail: Int  # mega fail word, 0 = ok, non-zero = tokens after a timed-out grid barrier are invalid

    def __init__(out self):
        self.fail = 0

    def json(self) -> String:
        return ",\"fail\":" + String(self.fail)
