"""Lane features, builder T2 (docs/design/features-lane.md): the request keys the loop engines refuse or read,
jump-forward and thinking-budget bookkeeping (both feed known rows through the prompt-replay branch of
step_window), draft-source choice for the dense verify window, and request priority. Keys are read from the
raw request line with json_key / json_int / json_float, so no other builder's struct is needed."""
from std.math import ceildiv
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from layout import TileTensor, row_major
from registry import *
from window import WindowBufs, WindowCfg, WindowState, step_window, tok_line
from sample import SAMP_THREADS
from fuse import amar_fuse_stats, FUSE_MAX
from serve_proto import json_key, json_int, json_float, json_str, is_cancel_line, json_value_span
from grammar_rt import GrammarRuntime, compile_regex_matcher, reasoning_boundary_observe
from grammar.automaton import Bitset
from ngram import ngram_propose
from suffix import SuffixIndex

comptime fz_l = row_major[MROWS, VOCAB]()
comptime fs_l = row_major[3 * FUSE_MAX]()


def shaping_keys() -> List[String]:
    var k = List[String]()
    for s in ["logit_bias", "typical_p", "top_n_sigma", "dynatemp_range", "dynatemp_exponent", "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers", "xtc_probability", "xtc_threshold", "psv_scale", "psv_seed"]:
        k.append(String(s))
    return k^


def _int_list(line: String, key: String) -> List[Int]:
    var out = List[Int]()
    var i = json_key(line, key)
    if i < 0:
        return out^
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 91:
        return out^
    i += 1
    while True:
        while i < len(b) and (b[i] == 32 or b[i] == 44):
            i += 1
        if i >= len(b) or b[i] == 93:
            break
        var v = 0
        if not json_int(line, i, v):
            break
        out.append(v)
    return out^


struct LoopReq(Copyable, Movable):
    var shape: String
    var dola: Bool
    var has_regex: Bool
    var regex: String
    var jump: Int
    var draft: String
    var budget: Int
    var entropy: Float64
    var erun: Int
    var think_end: List[Int]
    var think_close: List[Int]
    var priority: Int
    var lora: Bool
    var err: String

    def __init__(out self):
        self.shape = ""
        self.dola = False
        self.has_regex = False
        self.regex = ""
        self.jump = -1
        self.draft = ""
        self.budget = -1
        self.entropy = -1.0
        self.erun = 24
        self.think_end = List[Int]()
        self.think_close = List[Int]()
        self.priority = 5
        self.lora = False
        self.err = ""

    def think_any(self) -> Bool:
        return self.budget >= 0 or self.entropy >= 0.0

    def spec_off(self) -> Bool:
        return self.shape != "" or self.dola or self.entropy >= 0.0 or self.has_regex

    def refuse_seqs(self) -> String:
        if self.shape != "":
            return self.shape + ": not served on the BARO_SEQS path (single-sequence engine only)"
        if self.dola:
            return "dola_layer: not served on the BARO_SEQS path (single-sequence engine only)"
        if self.has_regex:
            return "regex: not served on the BARO_SEQS path (single-sequence engine only)"
        if self.think_any():
            return "think_budget / think_entropy: not served on the BARO_SEQS path (single-sequence engine only)"
        return self.refuse_single()

    def refuse_single(self) -> String:
        if self.lora:
            return "lora: this engine has no adapter support (the spark engine serves lora)"
        return ""


def scan_loop(line: String) -> LoopReq:
    var r = LoopReq()
    for k in shaping_keys():
        if json_key(line, k) >= 0:
            r.shape = k
            break
    r.dola = json_key(line, "dola_layer") >= 0
    r.lora = json_key(line, "lora") >= 0
    var i = json_key(line, "regex")
    if i >= 0:
        r.has_regex = True
        var rx = String("")
        if not json_str(line, i, rx):
            r.err = "regex: want a string"
        elif rx.byte_length() == 0 or rx.byte_length() > 4096:
            r.err = "regex: want 1 to 4096 bytes"
        r.regex = rx
    i = json_key(line, "jump_forward")
    if i >= 0:
        var b = line.as_bytes()
        r.jump = 1 if (i < len(b) and b[i] == 116) else 0
    i = json_key(line, "draft")
    if i >= 0:
        var d = String("")
        if not json_str(line, i, d) or not (d == "auto" or d == "mtp" or d == "ngram" or d == "suffix" or d == "off"):
            if r.err == "":
                r.err = "draft: want auto, mtp, ngram, suffix or off"
        r.draft = d
    i = json_key(line, "think_budget")
    if i >= 0:
        var v = 0
        if not json_int(line, i, v) or v < 0:
            if r.err == "":
                r.err = "think_budget: want an integer >= 0"
        r.budget = v
    i = json_key(line, "think_entropy")
    if i >= 0:
        var f = 0.0
        if not json_float(line, i, f) or f < 0.0:
            if r.err == "":
                r.err = "think_entropy: want a number >= 0 (nats)"
        r.entropy = f
    i = json_key(line, "think_entropy_run")
    if i >= 0:
        var v = 0
        if not json_int(line, i, v) or v < 1 or v > 1024:
            if r.err == "":
                r.err = "think_entropy_run: want an integer 1..1024"
        r.erun = v
    i = json_key(line, "priority")
    if i >= 0:
        var v = 0
        if not json_int(line, i, v) or v < 0 or v > 9:
            if r.err == "":
                r.err = "priority: want an integer 0..9"
        r.priority = v
    r.think_end = _int_list(line, "think_end")
    r.think_close = _int_list(line, "think_close")
    return r^


def req_priority(line: String) -> Int:
    var i = json_key(line, "priority")
    var v = 5
    if i >= 0 and json_int(line, i, v):
        return max(0, min(9, v))
    return 5


def pop_best(mut pending: List[String]) -> String:
    # Highest priority first, arrival order inside one priority; a cancel line outranks everything.
    var best = 0
    var bp = -1
    for i in range(len(pending)):
        var p = 10 if is_cancel_line(pending[i])[0] else req_priority(pending[i])
        if p > bp:
            bp = p
            best = i
    return pending.pop(best)


def sort_priority(mut pending: List[String]):
    # Stable insertion sort, highest priority first; cancel lines outrank every request.
    var out = List[String]()
    var pr = List[Int]()
    for i in range(len(pending)):
        var p = 10 if is_cancel_line(pending[i])[0] else req_priority(pending[i])
        var at = len(out)
        while at > 0 and pr[at - 1] < p:
            at -= 1
        out.insert(at, pending[i])
        pr.insert(at, p)
    pending = out^


def prompt_len(line: String) -> Int:
    return len(_int_list(line, "prompt"))


def cont_line(line: String, ids: List[Int], n: Int) -> String:
    # The request line of a parked sequence: same fields, `prompt` = prompt + generated ids, `n` = what is left.
    var pi = json_key(line, "prompt")
    var ni = json_key(line, "n")
    var pe = json_value_span(line, pi) if pi >= 0 else -1
    var ne = json_value_span(line, ni) if ni >= 0 else -1
    if pi < 0 or ni < 0 or pe < 0 or ne < 0:
        return ""
    var arr = String("[")
    for i in range(len(ids)):
        if i > 0:
            arr += ","
        arr += String(ids[i])
    arr += "]"
    var nv = String(n)
    if pi < ni:
        return String(line[byte=0:pi]) + arr + String(line[byte=pe:ni]) + nv + String(line[byte=ne:])
    return String(line[byte=0:ni]) + nv + String(line[byte=ne:pi]) + arr + String(line[byte=pe:])


struct Think(Copyable, Movable):
    var on: Bool
    var in_think: Bool
    var budget: Int
    var thr: Float64
    var run: Int
    var run_n: Int
    var end_ids: List[Int]
    var close_ids: List[Int]
    var tokens: Int
    var why: String
    var tail: List[Int]

    def __init__(out self):
        self.on = False
        self.in_think = False
        self.budget = 0
        self.thr = -1.0
        self.run = 24
        self.run_n = 0
        self.end_ids = List[Int]()
        self.close_ids = List[Int]()
        self.tokens = 0
        self.why = "none"
        self.tail = List[Int]()

    def see(mut self, tok: Int):
        if not self.in_think:
            return
        self.tokens += 1
        self.tail.append(tok)
        var n = len(self.end_ids)
        if n > 0 and len(self.tail) >= n:
            var same = True
            for j in range(n):
                if self.tail[len(self.tail) - n + j] != self.end_ids[j]:
                    same = False
                    break
            if same:
                self.in_think = False
        if len(self.tail) > 64:
            var keep = List[Int]()
            for j in range(len(self.tail) - 32, len(self.tail)):
                keep.append(self.tail[j])
            self.tail = keep^

    def entropy(mut self, h: Float64):
        if not self.in_think or self.thr < 0.0:
            return
        if h < self.thr:
            self.run_n += 1
        else:
            self.run_n = 0

    def due(self) -> String:
        if not self.in_think:
            return ""
        if self.budget > 0 and self.tokens >= self.budget:
            return "budget"
        if self.thr >= 0.0 and self.run_n >= self.run:
            return "entropy"
        return ""


struct LoopRun(Copyable, Movable):
    var jf: Bool
    var gforced: Int
    var think: Think
    var seen: Int
    var h_n: Int
    var h_run: Int

    def __init__(out self):
        self.jf = False
        self.gforced = 0
        self.think = Think()
        self.seen = 0
        self.h_n = 0
        self.h_run = 0

    def active(self) -> Bool:
        return self.jf or self.think.on

    def want_entropy(self) -> Bool:
        return self.think.on and self.think.thr >= 0.0

    def done_words(self) -> String:
        var out = String("")
        if self.jf:
            out += ",\"gforced\":" + String(self.gforced)
        if self.think.on:
            out += ",\"think_tokens\":" + String(self.think.tokens) + ",\"think_forced\":\"" + self.think.why + "\""
        return out^


def loop_arm(lq: LoopReq, n_prompt: Int, has_grammar: Bool, reasoning: Bool) raises -> LoopRun:
    var lp = LoopRun()
    lp.seen = n_prompt - 1
    var jenv = getenv("BARO_JUMP_FORWARD", "1") == "1"
    lp.jf = has_grammar and (lq.jump == 1 or (lq.jump < 0 and jenv))
    var budget = lq.budget
    if budget < 0:
        budget = atol(getenv("BARO_THINK_BUDGET", "0"))
    if (budget > 0 or lq.entropy >= 0.0) and len(lq.think_end) > 0 and len(lq.think_close) > 0 and reasoning:
        lp.think.on = True
        lp.think.in_think = True
        lp.think.budget = max(budget, 0)
        lp.think.thr = lq.entropy
        lp.think.run = lq.erun
        lp.think.end_ids = lq.think_end.copy()
        lp.think.close_ids = lq.think_close.copy()
    return lp^


def think_arm_error(lq: LoopReq) -> String:
    if lq.think_any() and (len(lq.think_end) == 0 or len(lq.think_close) == 0):
        return "think_budget / think_entropy need think_end and think_close token ids (the front sends them)"
    return ""


def regex_arm(mut st: WindowState, mut grt: Optional[GrammarRuntime], packdir: String, lq: LoopReq, reasoning: Bool, has_schema: Bool) raises -> String:
    # The request's `regex` becomes the whole-reply matcher, armed like a response_format schema ("" = armed or absent).
    if not lq.has_regex:
        return ""
    if has_schema:
        return "regex: cannot be combined with response_format"
    if not grt:
        grt = Optional(GrammarRuntime(packdir))
    if grt.value().vocab_size != VOCAB:
        return "regex: grammar vocab_size " + String(grt.value().vocab_size) + " != engine VOCAB " + String(VOCAB) + " (stale pack?)"
    try:
        st.grammar = Optional(compile_regex_matcher(grt.value(), lq.regex))
    except e:
        var m = String(e)
        return m if m.startswith("regex:") else "regex: " + m
    st.grammar_pending_think = reasoning
    st.grammar_mask = Bitset(VOCAB)
    return ""


def entropy_row0(ctx: DeviceContext, b: WindowBufs) raises -> Float64:
    var X = TileTensor(b.logits_d, fz_l)
    var S = TileTensor(b.p_32_d, fs_l)
    var rv = SIMD[DType.int32, FUSE_MAX](0)
    ctx.enqueue_function[amar_fuse_stats[type_of(fz_l), type_of(fs_l)]](X, S, rv, Int32(VOCAB), grid_dim=1, block_dim=SAMP_THREADS)
    var h = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.enqueue_copy(dst_buf=h, src_buf=DeviceBuffer[DType.float32](ctx, b.p_32_d.unsafe_ptr(), 3, owning=False))
    ctx.synchronize()
    return Float64(h[2])


def feed_known(ctx: DeviceContext, mut b: WindowBufs, cfg: WindowCfg, mut st: WindowState, ids: List[Int]) raises:
    # The ids become tokens st.pos + 1 .. st.pos + k; their rows run through the prompt-replay branch (no draw),
    # so the next step is an ordinary m = 1 step whose token is the one after the last known id.
    var k = len(ids)
    var fh = ctx.enqueue_create_host_buffer[DType.int32](k)
    for i in range(k):
        fh[i] = Int32(ids[i])
    ctx.enqueue_copy(dst_buf=DeviceBuffer[DType.int32](ctx, b.toks_d.unsafe_ptr().unsafe_offset(st.pos + 1), k, owning=False), src_buf=fh)
    ctx.synchronize()
    var c = cfg.copy()
    c.n_prompt = st.pos + k + 1
    c.replay_m = MROWS
    var target = st.pos + k
    while st.pos < target:
        step_window(ctx, b, c, st)


def _ends_with_stop(gen: List[Int], stop_seqs: List[List[Int]]) -> Bool:
    for si in range(len(stop_seqs)):
        var L = len(stop_seqs[si])
        if L == 0 or L > len(gen):
            continue
        var ok = True
        for k in range(L):
            if gen[len(gen) - L + k] != stop_seqs[si][k]:
                ok = False
                break
        if ok:
            return True
    return False


def loop_after_step(
    ctx: DeviceContext, mut b: WindowBufs, cfg: WindowCfg, mut st: WindowState, mut lp: LoopRun, pos_before: Int,
    n_prompt: Int, n_total: Int, serve: Bool, stop_seqs: List[List[Int]], req_id: Int,
) raises -> Bool:
    # Called after a step that produced tokens. Observes them for the thinking span, decides the known ids
    # (think close, else the grammar's forced run), prints them as tokens and runs their rows. True when a stop
    # sequence completed inside the known ids.
    if st.pos < n_prompt or st.pos <= lp.seen:
        return False
    var first = lp.seen + 1
    var newn = st.pos - lp.seen
    var fresh = List[Int]()
    if lp.think.on or len(stop_seqs) > 0:
        var nh = ctx.enqueue_create_host_buffer[DType.int32](newn)
        ctx.enqueue_copy(dst_buf=nh, src_buf=DeviceBuffer[DType.int32](ctx, b.toks_d.unsafe_ptr().unsafe_offset(first), newn, owning=False))
        ctx.synchronize()
        for i in range(newn):
            fresh.append(Int(nh[i]))
    lp.seen = st.pos
    if lp.think.on:
        for t in fresh:
            lp.think.see(t)
        if lp.want_entropy() and lp.think.in_think and st.pos - pos_before == 1:
            lp.think.entropy(entropy_row0(ctx, b))
    var cap = min(MROWS - 1, n_total - 1 - st.pos)
    if cap < 1:
        return False
    var ids = List[Int]()
    var from_jf = False
    var why = lp.think.due() if lp.think.on else String("")
    if why != "":
        for t in lp.think.close_ids:
            if len(ids) < cap:
                ids.append(t)
        lp.think.why = why
        lp.think.in_think = False
        if st.grammar and st.grammar_pending_think:
            for t in ids:
                if st.grammar_pending_think and reasoning_boundary_observe(st.grammar_think_buf, st.grammar.value().vocab[].token_bytes[t]):
                    st.grammar_pending_think = False
    elif lp.jf and st.grammar and not st.grammar_pending_think and not st.grammar_stop and not st.grammar_tool and st.tool_re == "":
        var n = st.grammar.value().forced(ids, cap)
        from_jf = n > 0
    if len(ids) == 0:
        return False
    var stop_hit = False
    if len(stop_seqs) > 0:
        var maxl = 1
        for si in range(len(stop_seqs)):
            maxl = max(maxl, len(stop_seqs[si]))
        var nh2 = ctx.enqueue_create_host_buffer[DType.int32](min(maxl, st.pos + 1 - n_prompt) if st.pos + 1 > n_prompt else 1)
        var have = min(maxl, st.pos + 1 - n_prompt)
        var gen = List[Int]()
        if have > 0:
            ctx.enqueue_copy(dst_buf=nh2, src_buf=DeviceBuffer[DType.int32](ctx, b.toks_d.unsafe_ptr().unsafe_offset(st.pos + 1 - have), have, owning=False))
            ctx.synchronize()
            for i in range(have):
                gen.append(Int(nh2[i]))
        var keep = 0
        for i in range(len(ids)):
            gen.append(ids[i])
            keep = i + 1
            if _ends_with_stop(gen, stop_seqs):
                stop_hit = True
                break
        while len(ids) > keep:
            _ = ids.pop()
    if serve:
        for t in ids:
            print(tok_line(req_id, t))
    if from_jf:
        lp.gforced += len(ids)
    lp.seen = st.pos + len(ids)
    if lp.think.on and lp.think.in_think:
        for t in ids:
            lp.think.see(t)
    feed_known(ctx, b, cfg, st, ids)
    if st.grammar and st.grammar.value().is_terminated() and not st.grammar_pending_think:
        st.grammar_stop = True
    return stop_hit


struct DraftStats(Copyable, Movable):
    var md: Int
    var ma: Int
    var nd: Int
    var na: Int
    var sd: Int
    var sa: Int
    var on: Bool

    def __init__(out self):
        self.md = 0
        self.ma = 0
        self.nd = 0
        self.na = 0
        self.sd = 0
        self.sa = 0
        self.on = False

    def add(mut self, src: Int, drafted: Int, accepted: Int):
        if src == 1:
            self.nd += drafted
            self.na += accepted
        elif src == 2:
            self.sd += drafted
            self.sa += accepted
        else:
            self.md += drafted
            self.ma += accepted

    def json(self) -> String:
        if not self.on:
            return ""
        return ",\"draft_src\":{\"mtp\":[" + String(self.md) + "," + String(self.ma) + "],\"ngram\":[" + String(self.nd) + "," + String(self.na) + "],\"suffix\":[" + String(self.sd) + "," + String(self.sa) + "]}"


def draft_propose(history: List[Int], suffix: SuffixIndex, use_suf: Bool, use_ng: Bool, limit: Int, suf_min: Int, ng_min: Int, mut src: Int) -> List[Int]:
    # suffix first when it matches at least suf_min tokens, else prompt lookup when it proposes at least ng_min
    src = 0
    if limit < 1:
        return List[Int]()
    if use_suf:
        var ml = 0
        var p = suffix.propose(history, limit, suf_min, ml)
        if len(p) > 0:
            src = 2
            return p^
    if use_ng:
        var p = ngram_propose(history, limit, ng_min)
        if len(p) > 0:
            src = 1
            return p^
    return List[Int]()


def sync_history(ctx: DeviceContext, mut b: WindowBufs, mut history: List[Int], mut hist_end: Int, pos: Int) raises:
    if len(history) == 0:
        hist_end = pos + 1 - min(pos + 1, 4096)
    var hn = min(pos + 1 - hist_end, 4096)
    if hn > 0:
        ctx.enqueue_copy(dst_buf=b.pen_hist_h.create_sub_buffer[DType.int32](0, hn), src_buf=DeviceBuffer[DType.int32](ctx, b.toks_d.unsafe_ptr().unsafe_offset(pos + 1 - hn), hn, owning=False))
        ctx.synchronize()
        for hi in range(hn):
            history.append(Int(b.pen_hist_h[hi]))
        hist_end = pos + 1
