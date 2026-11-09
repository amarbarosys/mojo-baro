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


struct DoneWords:
    """Extra fields of the done line, one word per terminal state (docs/lanes/2026-11-09-fsm-fixes.md,
    Wire seam). The engine fills the ones it knows and appends json() once, at both done-line sites."""
    var fail: Int  # mega fail word, 0 = ok, non-zero = tokens after a timed-out grid barrier are invalid

    def __init__(out self):
        self.fail = 0

    def json(self) -> String:
        return ",\"fail\":" + String(self.fail)
