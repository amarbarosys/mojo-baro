"""Host side of the logit shaping stages (lane features items 1 and 2): which stages a request arms, the
DRY repetition penalty (Z algorithm over the request's token tail, restart at breaker tokens), the merge of
logit_bias and DRY into the one sparse list kernels/logit_shape.mojo adds, and the per-request state that
serve/window.mojo keeps (token mirror, breaker cache, lazily loaded vocab, stage bit mask).

Pure host code: no accelerator, no registry import, so serve/sample_ref.mojo's brute-force oracle and
kernels/test_logit_shape.mojo can test it without an engine build.
"""
from std.collections import Dict
from std.math import pow
from std.memory import ArcPointer
from max.gpu.host import DeviceBuffer, HostBuffer

from serve_proto import SampleParams
from grammar.vocab import Vocab

comptime SH_BIAS = 1
comptime SH_DRY = 2
comptime SH_SIGMA = 4
comptime SH_TYPICAL = 8
comptime SH_XTC = 16
comptime SH_DYN = 32
comptime DRY_CAP = 4096
comptime BAN = Float32(-100.0)


def kernel_stages(s: SampleParams) -> Bool:
    return s.top_n_sigma > 0 or s.typical_p < 1.0 or s.xtc_probability > 0 or (s.dynatemp_range > 0 and s.temperature > 0)


def shape_active(s: SampleParams) -> Bool:
    return len(s.logit_bias_ids) > 0 or s.dry_multiplier > 0 or kernel_stages(s)


def shape_armed(s: SampleParams) -> Int:
    var m = 0
    if len(s.logit_bias_ids) > 0:
        m |= SH_BIAS
    if s.dry_multiplier > 0:
        m |= SH_DRY
    if s.top_n_sigma > 0:
        m |= SH_SIGMA
    if s.typical_p < 1.0:
        m |= SH_TYPICAL
    if s.xtc_probability > 0:
        m |= SH_XTC
    if s.dynatemp_range > 0 and s.temperature > 0:
        m |= SH_DYN
    return m


def shape_word(mask: Int) -> String:
    var out = String("")
    var names = ["bias", "dry", "sigma", "typical", "xtc", "dyn"]
    for i in range(6):
        if (mask >> i) & 1 == 1:
            out += ("," if out.byte_length() > 0 else "") + names[i]
    return out


def token_has_breaker(tb: List[UInt8], breakers: List[String]) -> Bool:
    for bi in range(len(breakers)):
        var b = breakers[bi].as_bytes()
        var bl = len(b)
        if bl == 0 or bl > len(tb):
            continue
        for s in range(len(tb) - bl + 1):
            var ok = True
            for k in range(bl):
                if tb[s + k] != b[k]:
                    ok = False
                    break
            if ok:
                return True
    return False


def z_array(s: List[Int]) -> List[Int]:
    var n = len(s)
    var z = List[Int](length=n, fill=0)
    if n == 0:
        return z^
    z[0] = n
    var l = 0
    var r = 0
    for i in range(1, n):
        var k = 0
        if i < r:
            k = min(r - i, z[i - l])
        while i + k < n and s[k] == s[i + k]:
            k += 1
        z[i] = k
        if i + k > r:
            l = i
            r = i + k
    return z^


def dry_pairs(hist: List[Int], brk: List[Bool], s: SampleParams, mut ids: List[Int], mut vals: List[Float32]):
    # hist = the request's token tail (prompt and generated), oldest first, already cut to dry_penalty_last_n;
    # brk[j] = hist[j] is a sequence breaker. Appends one (token, -penalty) per candidate whose longest repeated
    # suffix reaches dry_allowed_length.
    var n = len(hist)
    if s.dry_multiplier <= 0 or n <= s.dry_allowed_length:
        return
    var limit = n
    for j in range(n):
        if brk[n - 1 - j]:
            limit = j
            break
    if limit < s.dry_allowed_length:
        return
    var rev = List[Int](capacity=n)
    for j in range(n):
        rev.append(hist[n - 1 - j])
    var z = z_array(rev)
    var best = Dict[Int, Int]()
    for k in range(1, n):
        var m = min(z[k], limit)
        if m >= s.dry_allowed_length:
            var t = rev[k - 1]
            if m > best.get(t, 0):
                best[t] = m
    for e in best.items():
        var pen = s.dry_multiplier * pow(s.dry_base, Float64(e.value - s.dry_allowed_length))
        if pen > 1.0e4:
            pen = 1.0e4
        ids.append(e.key)
        vals.append(Float32(-pen))


def merge_pairs(s: SampleParams, dry_ids: List[Int], dry_vals: List[Float32], cap: Int, mut ids: List[Int32], mut vals: List[Float32]) raises:
    # One entry per token: logit_bias values clamped to [-100, 100] (<= -100 bans), DRY penalties added;
    # more than cap entries keep all bias entries and the largest DRY penalties.
    var acc = Dict[Int, Float32]()
    var order = List[Int]()
    for i in range(len(s.logit_bias_ids)):
        var t = s.logit_bias_ids[i]
        if t not in acc:
            acc[t] = Float32(0)
            order.append(t)
        acc[t] = acc[t] + Float32(s.logit_bias_vals[i])
    var room = cap - len(order)
    var pick = List[Int]()
    for i in range(len(dry_ids)):
        pick.append(i)
    if len(pick) > room:
        for a in range(1, len(pick)):
            var key = pick[a]
            var b = a
            while b > 0 and dry_vals[pick[b - 1]] > dry_vals[key]:
                pick[b] = pick[b - 1]
                b -= 1
            pick[b] = key
    for q in range(min(room, len(pick))):
        var i = pick[q]
        var t = dry_ids[i]
        if t not in acc:
            acc[t] = Float32(0)
            order.append(t)
        acc[t] = acc[t] + dry_vals[i]
    for t in order:
        ids.append(Int32(t))
        vals.append(max(acc[t], BAN))


struct ShapeState(Copyable, Movable):
    var ran: Int
    var dola_ran: Bool
    var primed: Bool
    var hist: List[Int]
    var hist_end: Int
    var brk: Dict[Int, Bool]
    var vocab: Optional[ArcPointer[Vocab]]
    var ids_d: Optional[DeviceBuffer[DType.int32]]
    var vals_d: Optional[DeviceBuffer[DType.float32]]
    var npair_d: Optional[DeviceBuffer[DType.int32]]
    var s_d: Optional[DeviceBuffer[DType.float32]]
    var ids_h: Optional[HostBuffer[DType.int32]]
    var vals_h: Optional[HostBuffer[DType.float32]]
    var npair_h: Optional[HostBuffer[DType.int32]]
    var tok_h: Optional[HostBuffer[DType.int32]]

    def __init__(out self):
        self.ran = 0
        self.dola_ran = False
        self.primed = False
        self.hist = List[Int]()
        self.hist_end = 0
        self.brk = Dict[Int, Bool]()
        self.vocab = None
        self.ids_d = None
        self.vals_d = None
        self.npair_d = None
        self.s_d = None
        self.ids_h = None
        self.vals_h = None
        self.npair_h = None
        self.tok_h = None

    def reset(mut self):
        self.ran = 0
        self.dola_ran = False
        self.primed = False
        self.hist = List[Int]()
        self.hist_end = 0
        self.brk = Dict[Int, Bool]()
