"""Generic line protocol helpers, shared between every engine binary that
speaks serve/PROTOCOL.md over stdin/stdout (BARO_SERVE=1): the byte-scanner
JSON reader, the request line parser, and the sampler-field struct it fills.

Extracted verbatim out of serve/engine.mojo (M4, briefs/2026-09-15-wiring-lane.md):
this file carried none of qwen35's model logic, so moving it here and having
engine.mojo import it instead of defining it locally is a refactor, not a
rewrite -- qwen35/qwen35moe behavior is unchanged. serve/spark.mojo (the
dense-family engine) imports the same functions rather than re-implementing
the wire format, per serve/PROTOCOL.md's own instruction to reuse the
existing protocol.
"""
from std.ffi import c_ssize_t, external_call


def read_line(fd: Int) raises -> Optional[String]:
    # One line from fd, newline stripped; None at EOF with nothing buffered.
    var buf = List[UInt8]()
    var b = List[UInt8](unsafe_uninit_length=1)
    while True:
        var n = external_call["__read", c_ssize_t](fd, b.unsafe_ptr(), 1)
        if n <= 0:
            if len(buf) == 0:
                return None
            break
        if b[0] == 10:
            break
        buf.append(b[0])
    return String(from_utf8=Span[UInt8](buf))


def cancel_pending(fd: Int, req_id: Int, mut pending: List[String]) raises -> Bool:
    # Non-blocking check for a "{"cancel":ID}" line on fd, once per
    # step_window call. poll(fd, POLLIN, 0) never blocks; a hit means the
    # writer's single write() of a short line is already in the pipe, so the
    # blocking read_line below will not stall on a torn line.
    var pfd = List[UInt8](unsafe_uninit_length=8)
    var p = pfd.unsafe_ptr()
    p.unsafe_bitcast[Int32]().unsafe_offset(0)[] = Int32(fd)
    p.unsafe_bitcast[Int16]().unsafe_offset(2)[] = Int16(1)  # events = POLLIN
    p.unsafe_bitcast[Int16]().unsafe_offset(3)[] = Int16(0)  # revents
    var r = external_call["poll", Int32](p, UInt64(1), Int32(0))
    if r <= 0 or (Int(p.unsafe_bitcast[Int16]().unsafe_offset(3)[]) & 1) == 0:
        return False
    var line_in = read_line(fd)
    if not line_in:
        return False
    var line = line_in.value()
    var cancel = is_cancel_line(line)
    var cid = cancel[1]
    if not cancel[0]:
        # Not a cancel: this is the NEXT REQUEST, already in the pipe because
        # the client queued it while this one was still decoding. Hand it back
        # to the request loop. Dropping it here silently ate 19 of 20 requests
        # the first time bench/force-ab-serve.sh was ever run (2026-09-12).
        pending.append(line)
        return False
    return cid == req_id


def is_cancel_line(line: String) -> Tuple[Bool, Int]:
    # The one definition of a {"cancel":ID} line, for every engine (B-M12): the key with an integer value
    # and no request body. A request line never carries "cancel" as a key of its own.
    var i = json_key(line, "cancel")
    var cid = 0
    if i < 0 or json_key(line, "prompt") >= 0 or not json_int(line, i, cid):
        return (False, 0)
    return (True, cid)


def idle_cancel_note(cid: Int) -> String:
    # One defined behaviour for a cancel that arrives while nothing decodes: drop it, say so (a log line, not JSON).
    return "cancel: id " + String(cid) + " is not decoding, dropped"


def _pos(r: Int) -> Int:
    return r


def _pos(r: Optional[Int]) -> Int:
    return r.or_else(-1)


def json_key(line: String, key: String) -> Int:
    # Index of the first byte of the value for "key": ..., or -1.
    var i = _pos(line.find(String("\"") + key + "\""))
    if i < 0:
        return -1
    var b = line.as_bytes()
    i += key.byte_length() + 2
    while i < len(b) and (b[i] == 32 or b[i] == 9):
        i += 1
    if i >= len(b) or b[i] != 58:
        return -1
    i += 1
    while i < len(b) and (b[i] == 32 or b[i] == 9):
        i += 1
    return i


def json_str(line: String, mut i: Int, mut v: String) -> Bool:
    # Plain JSON string at i: no escapes other than \\ and \" (paths never
    # need more). False when i is not at an opening quote or unterminated.
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 34:
        return False
    i += 1
    var out = List[UInt8]()
    while i < len(b) and b[i] != 34:
        if b[i] == 92 and i + 1 < len(b):
            i += 1
        out.append(b[i])
        i += 1
    if i >= len(b):
        return False
    v = String(unsafe_from_utf8=Span(out))
    return True


def json_space(b: UInt8) -> Bool:
    return b == 32 or b == 9 or b == 10 or b == 13


def json_int(line: String, mut i: Int, mut v: Int) -> Bool:
    var b = line.as_bytes()
    var neg = False
    if i < len(b) and b[i] == 45:
        neg = True
        i += 1
    if i >= len(b) or b[i] < 48 or b[i] > 57:
        return False
    if b[i] == 48 and i + 1 < len(b) and b[i + 1] >= 48 and b[i + 1] <= 57:
        return False
    var upper = UInt64(Int.MAX) + UInt64(1 if neg else 0)
    var magnitude = UInt64(0)
    while i < len(b) and b[i] >= 48 and b[i] <= 57:
        var digit = UInt64(b[i] - 48)
        if magnitude > (upper - digit) // 10:
            return False
        magnitude = magnitude * 10 + digit
        i += 1
    if i < len(b) and not (json_space(b[i]) or b[i] == 44 or b[i] == 93 or b[i] == 125):
        return False
    if neg and magnitude > UInt64(Int.MAX):
        v = Int.MIN
    else:
        v = -Int(magnitude) if neg else Int(magnitude)
    return True


def json_float(line: String, mut i: Int, mut v: Float64) -> Bool:
    # Plain decimal (sign, digits, optional '.', digits); no exponent form --
    # none of the sampler fields need one.
    var b = line.as_bytes()
    var neg = False
    if i < len(b) and b[i] == 45:
        neg = True
        i += 1
    var have = False
    var ip: Float64 = 0
    while i < len(b) and b[i] >= 48 and b[i] <= 57:
        ip = ip * 10 + Float64(Int(b[i] - 48))
        i += 1
        have = True
    var frac: Float64 = 0
    if i < len(b) and b[i] == 46:
        i += 1
        var scale: Float64 = 1
        while i < len(b) and b[i] >= 48 and b[i] <= 57:
            scale /= 10
            frac += Float64(Int(b[i] - 48)) * scale
            i += 1
            have = True
    if i < len(b) and not (json_space(b[i]) or b[i] == 44 or b[i] == 93 or b[i] == 125):
        return False
    v = ip + frac
    if neg:
        v = -v
    return have


@fieldwise_init
struct SampleParams(Copyable, Movable):
    # C3 (bench/chat-protocol.md): parsed from the wire, not yet acted on --
    # the live decode loop still always takes the greedy/MTP path. Ready for
    # serve/sample_ref.mojo (host reference) or kernels/sample.mojo (device,
    # lane-KSAMP) to read once either is wired in. temperature <= 0 means
    # "off" throughout, matching both references' own convention.
    var temperature: Float64
    var top_p: Float64
    var top_k: Int
    var min_p: Float64
    var seed: UInt64
    var presence_penalty: Float64
    var frequency_penalty: Float64
    # Item 4, briefs/2026-09-16-sampling-all-models-lane.md: 0 means "off",
    # matching every other field's convention here. Bounded to
    # kernels/sample.mojo's amar_topn_probs CAP (<= 20) by the caller.
    var top_logprobs: Int
    # HTTP latent stream extensions: raw post-final-norm hidden rows and
    # pre-penalty logits, emitted after each generated token.
    var hidden: Int
    var logits_topk: Int
    # P0a-e: 1 asks for the last prompt token's post-final-norm hidden row,
    # L2-normalized, as one {"id":ID,"embed":[...]} line before the first
    # token line. Not a sampling knob; it rides here so parse_request keeps
    # its signature across the three harnesses that call it.
    var embed: Int
    # Fusion (docs/plans/2026-11-30-fusion-program.md): requests with the same fuse_group > 0 decode in
    # lockstep on one BARO_SEQS engine; per step their log-probs are combined (fuse_mode 0 weighted, 1 entropy
    # weighted, 2 most confident row, 3 contrast row0 - alpha * rest with a plausibility cut) and one token is
    # drawn and appended to every member. fuse_k = members expected; decode waits until all are admitted.
    var fuse_group: Int
    var fuse_k: Int
    var fuse_w: Float64
    var fuse_mode: Int
    var fuse_alpha: Float64
    # Lane features (docs/design/features-lane.md 3.1), T1 shaping: every field keeps its "off" default when the
    # wire key is absent, so an old request line behaves as before. Order of stages: bias, DRY, top_n_sigma,
    # typical_p, XTC, dynatemp, then the existing sampler.
    var logit_bias_ids: List[Int]
    var logit_bias_vals: List[Float64]
    var typical_p: Float64
    var top_n_sigma: Float64
    var dynatemp_range: Float64
    var dynatemp_exponent: Float64
    var dry_multiplier: Float64
    var dry_base: Float64
    var dry_allowed_length: Int
    var dry_penalty_last_n: Int
    var dry_breakers: List[String]
    var xtc_probability: Float64
    var xtc_threshold: Float64
    # PSV: member bias x[i] += psv_scale * z(psv_seed, i) before the fuse combine. DoLa: dola_layer < 0 = off.
    var psv_scale: Float64
    var psv_seed: UInt64
    var dola_layer: Int
    var dola_alpha: Float64
    var dola_beta: Float64


def default_sample_params() -> SampleParams:
    var breakers = List[String]()
    breakers.append(String("\n"))
    breakers.append(String(":"))
    breakers.append(String("\""))
    breakers.append(String("*"))
    return SampleParams(temperature=0, top_p=1.0, top_k=0, min_p=0, seed=0, presence_penalty=0, frequency_penalty=0, top_logprobs=0, embed=0, hidden=0, logits_topk=0, fuse_group=0, fuse_k=0, fuse_w=1.0, fuse_mode=0, fuse_alpha=0.5, logit_bias_ids=List[Int](), logit_bias_vals=List[Float64](), typical_p=1.0, top_n_sigma=0, dynatemp_range=0, dynatemp_exponent=1.0, dry_multiplier=0, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=-1, dry_breakers=breakers^, xtc_probability=0, xtc_threshold=0.1, psv_scale=0, psv_seed=0, dola_layer=-1, dola_alpha=1.0, dola_beta=0.1)


def _json_str_esc(line: String, mut i: Int, mut v: String) -> Bool:
    # JSON string at i with the standard escapes (\n \t \r \b \f \/ \\ \" and \uXXXX below 0x80 or as UTF-8);
    # json_str drops every backslash and would turn "\n" into "n". False when not a string or unterminated.
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 34:
        return False
    i += 1
    var out = List[UInt8]()
    while i < len(b) and b[i] != 34:
        if b[i] == 92 and i + 1 < len(b):
            i += 1
            var c = b[i]
            if c == 110:
                out.append(10)
            elif c == 116:
                out.append(9)
            elif c == 114:
                out.append(13)
            elif c == 98:
                out.append(8)
            elif c == 102:
                out.append(12)
            elif c == 117 and i + 4 < len(b):
                var cp = 0
                for k in range(1, 5):
                    var h = Int(b[i + k])
                    var d = h - 48 if h <= 57 else (h - 87 if h >= 97 else h - 55)
                    cp = cp * 16 + d
                i += 4
                if cp < 0x80:
                    out.append(UInt8(cp))
                elif cp < 0x800:
                    out.append(UInt8(0xC0 | (cp >> 6)))
                    out.append(UInt8(0x80 | (cp & 0x3F)))
                else:
                    out.append(UInt8(0xE0 | (cp >> 12)))
                    out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
                    out.append(UInt8(0x80 | (cp & 0x3F)))
            else:
                out.append(c)
        else:
            out.append(b[i])
        i += 1
    if i >= len(b):
        return False
    i += 1
    v = String(unsafe_from_utf8=Span(out))
    return True


def _skip_ws(b: Span[UInt8, _], mut i: Int):
    while i < len(b) and (b[i] == 32 or b[i] == 9):
        i += 1


def _parse_shape_fields(line: String, mut sample: SampleParams) -> String:
    # Lane features item 1, 2, 9, 10 wire keys. Returns "" or the error text naming the key.
    var b = line.as_bytes()
    var fi = json_key(line, "logit_bias")
    if fi >= 0:
        if fi >= len(b) or b[fi] != 91:
            return "logit_bias must be an array of [id,bias] pairs"
        fi += 1
        var ids = List[Int]()
        var vals = List[Float64]()
        while True:
            while fi < len(b) and (b[fi] == 32 or b[fi] == 44):
                fi += 1
            if fi >= len(b):
                return "unterminated logit_bias array"
            if b[fi] == 93:
                break
            if b[fi] != 91:
                return "logit_bias entries must be [id,bias] pairs"
            fi += 1
            _skip_ws(b, fi)
            var tid = 0
            if not json_int(line, fi, tid) or tid < 0:
                return "logit_bias token id must be a non-negative integer"
            _skip_ws(b, fi)
            if fi >= len(b) or b[fi] != 44:
                return "logit_bias entries must be [id,bias] pairs"
            fi += 1
            _skip_ws(b, fi)
            var bv: Float64 = 0
            if not json_float(line, fi, bv) or bv < -100.0 or bv > 100.0:
                return "logit_bias bias must be a number from -100 to 100"
            _skip_ws(b, fi)
            if fi >= len(b) or b[fi] != 93:
                return "logit_bias entries must be [id,bias] pairs"
            fi += 1
            if len(ids) >= 256:
                return "logit_bias holds at most 256 pairs"
            ids.append(tid)
            vals.append(bv)
        sample.logit_bias_ids = ids^
        sample.logit_bias_vals = vals^
    fi = json_key(line, "typical_p")
    if fi >= 0 and (not json_float(line, fi, sample.typical_p) or sample.typical_p <= 0 or sample.typical_p > 1.0):
        return "typical_p must be a number in (0, 1]"
    fi = json_key(line, "top_n_sigma")
    if fi >= 0 and (not json_float(line, fi, sample.top_n_sigma) or sample.top_n_sigma < 0):
        return "top_n_sigma must be a number >= 0"
    fi = json_key(line, "dynatemp_range")
    if fi >= 0 and (not json_float(line, fi, sample.dynatemp_range) or sample.dynatemp_range < 0):
        return "dynatemp_range must be a number >= 0"
    fi = json_key(line, "dynatemp_exponent")
    if fi >= 0 and (not json_float(line, fi, sample.dynatemp_exponent) or sample.dynatemp_exponent <= 0):
        return "dynatemp_exponent must be a number > 0"
    fi = json_key(line, "dry_multiplier")
    if fi >= 0 and (not json_float(line, fi, sample.dry_multiplier) or sample.dry_multiplier < 0):
        return "dry_multiplier must be a number >= 0"
    fi = json_key(line, "dry_base")
    if fi >= 0 and (not json_float(line, fi, sample.dry_base) or sample.dry_base < 1.0):
        return "dry_base must be a number >= 1"
    fi = json_key(line, "dry_allowed_length")
    if fi >= 0 and (not json_int(line, fi, sample.dry_allowed_length) or sample.dry_allowed_length < 1):
        return "dry_allowed_length must be an integer >= 1"
    fi = json_key(line, "dry_penalty_last_n")
    if fi >= 0:
        if not json_int(line, fi, sample.dry_penalty_last_n) or sample.dry_penalty_last_n < -1:
            return "dry_penalty_last_n must be an integer >= -1"
        if sample.dry_penalty_last_n > 4096:
            sample.dry_penalty_last_n = 4096
    fi = json_key(line, "dry_sequence_breakers")
    if fi >= 0:
        if fi >= len(b) or b[fi] != 91:
            return "dry_sequence_breakers must be an array of strings"
        fi += 1
        var br = List[String]()
        while True:
            while fi < len(b) and (b[fi] == 32 or b[fi] == 44):
                fi += 1
            if fi >= len(b):
                return "unterminated dry_sequence_breakers array"
            if b[fi] == 93:
                break
            var sv = String("")
            if not _json_str_esc(line, fi, sv) or sv.byte_length() > 16:
                return "dry_sequence_breakers entries must be strings of at most 16 bytes"
            if len(br) >= 16:
                return "dry_sequence_breakers holds at most 16 strings"
            br.append(sv^)
        sample.dry_breakers = br^
    fi = json_key(line, "xtc_probability")
    if fi >= 0 and (not json_float(line, fi, sample.xtc_probability) or sample.xtc_probability < 0 or sample.xtc_probability > 1.0):
        return "xtc_probability must be a number from 0 to 1"
    fi = json_key(line, "xtc_threshold")
    if fi >= 0 and (not json_float(line, fi, sample.xtc_threshold) or sample.xtc_threshold < 0 or sample.xtc_threshold > 0.5):
        return "xtc_threshold must be a number from 0 to 0.5"
    fi = json_key(line, "psv_scale")
    if fi >= 0 and (not json_float(line, fi, sample.psv_scale) or sample.psv_scale < 0):
        return "psv_scale must be a number >= 0"
    fi = json_key(line, "psv_seed")
    if fi >= 0:
        var sd = 0
        if not json_int(line, fi, sd) or sd < 0:
            return "psv_seed must be a non-negative integer"
        sample.psv_seed = UInt64(sd)
    fi = json_key(line, "dola_layer")
    if fi >= 0 and (not json_int(line, fi, sample.dola_layer) or sample.dola_layer < -1):
        return "dola_layer must be an integer >= -1"
    fi = json_key(line, "dola_alpha")
    if fi >= 0 and (not json_float(line, fi, sample.dola_alpha) or sample.dola_alpha < 0):
        return "dola_alpha must be a number >= 0"
    fi = json_key(line, "dola_beta")
    if fi >= 0 and (not json_float(line, fi, sample.dola_beta) or sample.dola_beta <= 0 or sample.dola_beta >= 1.0):
        return "dola_beta must be a number in (0, 1)"
    return ""


def parse_request(
    line: String, mut id: Int, mut prompt: List[Int], mut n: Int, mut spec: Bool, mut has_spec: Bool, mut stop: List[List[Int]], mut ckpt: List[Int], mut sample: SampleParams,
    mut state_save: String, mut state_load: String, mut state_prefix: Bool,
    mut semantic_manifest_path: String, mut semantic_values_path: String, mut semantic_positions: Int, mut semantic_now_s: Int64,
) -> String:
    # {"id":INT,"prompt":[INT,...],"n":INT,"spec":BOOL,"stop":[[INT,...],...],
    #  "ckpt":[INT,...],"temperature":FLOAT,"top_p":FLOAT,"top_k":INT,
    #  "min_p":FLOAT,"seed":INT,"presence_penalty":FLOAT,
    #  "frequency_penalty":FLOAT,"top_logprobs":INT}; everything past prompt/n
    #  optional. Returns
    # "" on success, else the error text (id is set when it parsed).
    id = 0
    var i = json_key(line, "id")
    if i < 0 or not json_int(line, i, id):
        return "missing or non-integer id"
    i = json_key(line, "n")
    if i < 0 or not json_int(line, i, n):
        return "missing or non-integer n"
    i = json_key(line, "prompt")
    var b = line.as_bytes()
    if i < 0 or i >= len(b) or b[i] != 91:
        return "missing prompt array"
    i += 1
    while i < len(b) and json_space(b[i]):
        i += 1
    while True:
        if i >= len(b):
            return "unterminated prompt array"
        if b[i] == 93:
            break
        var v = 0
        if not json_int(line, i, v) or v < 0:
            return "prompt must hold non-negative integers"
        prompt.append(v)
        while i < len(b) and json_space(b[i]):
            i += 1
        if i >= len(b):
            return "unterminated prompt array"
        if b[i] == 93:
            break
        if b[i] != 44:
            return "prompt tokens must be separated by commas"
        i += 1
        while i < len(b) and json_space(b[i]):
            i += 1
        if i < len(b) and b[i] == 93:
            return "prompt must hold non-negative integers"
    has_spec = False
    i = json_key(line, "spec")
    if i >= 0:
        if line.as_bytes()[i] == 116:
            spec = True
            has_spec = True
        elif line.as_bytes()[i] == 102:
            spec = False
            has_spec = True
        else:
            return "spec must be true or false"
    var si = json_key(line, "stop")
    if si >= 0:
        if si >= len(b) or b[si] != 91:
            return "stop must be an array of arrays"
        si += 1
        while True:
            while si < len(b) and (b[si] == 32 or b[si] == 44):
                si += 1
            if si >= len(b):
                return "unterminated stop array"
            if b[si] == 93:
                break
            if b[si] != 91:
                return "stop entries must be arrays of token ids"
            si += 1
            var seq = List[Int]()
            while True:
                while si < len(b) and (b[si] == 32 or b[si] == 44):
                    si += 1
                if si >= len(b):
                    return "unterminated stop sequence"
                if b[si] == 93:
                    si += 1
                    break
                var v2 = 0
                if not json_int(line, si, v2) or v2 < 0:
                    return "stop sequence must hold non-negative integers"
                seq.append(v2)
            stop.append(seq^)
    var ci = json_key(line, "ckpt")
    if ci >= 0:
        if ci >= len(b) or b[ci] != 91:
            return "ckpt must be an array of integers"
        ci += 1
        while True:
            while ci < len(b) and (b[ci] == 32 or b[ci] == 44):
                ci += 1
            if ci >= len(b):
                return "unterminated ckpt array"
            if b[ci] == 93:
                break
            var v3 = 0
            if not json_int(line, ci, v3) or v3 < 0:
                return "ckpt must hold non-negative integers"
            ckpt.append(v3)
    # Checkpoint API (LatentOS plan 10 sec 8): per-request state file paths,
    # the same BAROST01 files BARO_STATE_SAVE / BARO_STATE_LOAD write and read.
    state_save = ""
    state_load = ""
    var ssi = json_key(line, "state_save")
    if ssi >= 0 and not json_str(line, ssi, state_save):
        return "state_save must be a string"
    var sli = json_key(line, "state_load")
    if sli >= 0 and not json_str(line, sli, state_load):
        return "state_load must be a string"
    state_prefix = False
    var spi = json_key(line, "state_prefix")
    if spi >= 0:
        if line.as_bytes()[spi] == 116:
            state_prefix = True
        elif line.as_bytes()[spi] != 102:
            return "state_prefix must be true or false"
        if state_prefix and state_load == "":
            return "state_prefix needs state_load"
    # Semantic latent (LatentOS plan 12 BX): per-request binding manifest and values
    semantic_manifest_path = ""
    semantic_values_path = ""
    semantic_positions = 0
    semantic_now_s = Int64(0)
    var smi = json_key(line, "semantic_manifest")
    if smi >= 0 and not json_str(line, smi, semantic_manifest_path):
        return "semantic_manifest must be a string"
    var svi = json_key(line, "semantic_values")
    if svi >= 0 and not json_str(line, svi, semantic_values_path):
        return "semantic_values must be a string"
    var spi2 = json_key(line, "semantic_positions")
    if spi2 >= 0:
        var ip = 0
        if not json_int(line, spi2, ip) or ip < 1:
            return "semantic_positions must be a positive integer"
        semantic_positions = ip
    var sni = json_key(line, "semantic_now_s")
    if sni >= 0:
        var iv = 0
        if not json_int(line, sni, iv) or iv <= 0:
            return "semantic_now_s must be a positive integer (epoch seconds)"
        semantic_now_s = Int64(iv)
    var fi = json_key(line, "temperature")
    if fi >= 0:
        var fv: Float64 = 0
        if not json_float(line, fi, fv):
            return "temperature must be a number"
        sample.temperature = fv
    fi = json_key(line, "top_p")
    if fi >= 0:
        var fv2: Float64 = 0
        if not json_float(line, fi, fv2):
            return "top_p must be a number"
        sample.top_p = fv2
    fi = json_key(line, "top_k")
    if fi >= 0:
        var iv = 0
        if not json_int(line, fi, iv):
            return "top_k must be an integer"
        sample.top_k = iv
    fi = json_key(line, "min_p")
    if fi >= 0:
        var fv3: Float64 = 0
        if not json_float(line, fi, fv3):
            return "min_p must be a number"
        sample.min_p = fv3
    fi = json_key(line, "seed")
    if fi >= 0:
        var iv2 = 0
        if not json_int(line, fi, iv2) or iv2 < 0:
            return "seed must be a non-negative integer"
        sample.seed = UInt64(iv2)
    fi = json_key(line, "presence_penalty")
    if fi >= 0:
        var fv4: Float64 = 0
        if not json_float(line, fi, fv4):
            return "presence_penalty must be a number"
        sample.presence_penalty = fv4
    fi = json_key(line, "frequency_penalty")
    if fi >= 0:
        var fv5: Float64 = 0
        if not json_float(line, fi, fv5):
            return "frequency_penalty must be a number"
        sample.frequency_penalty = fv5
    fi = json_key(line, "top_logprobs")
    if fi >= 0:
        var iv3 = 0
        if not json_int(line, fi, iv3) or iv3 < 0:
            return "top_logprobs must be a non-negative integer"
        sample.top_logprobs = iv3
    fi = json_key(line, "embed")
    if fi >= 0:
        if line.as_bytes()[fi] == 116:
            sample.embed = 1
        elif line.as_bytes()[fi] != 102:
            return "embed must be true or false"
    fi = json_key(line, "hidden")
    if fi >= 0:
        if line.as_bytes()[fi] == 116:
            sample.hidden = 1
        elif line.as_bytes()[fi] != 102:
            return "hidden must be true or false"
    fi = json_key(line, "logits_topk")
    if fi >= 0:
        var iv4 = 0
        if not json_int(line, fi, iv4) or iv4 < 0 or iv4 > 20:
            return "logits_topk must be an integer from 0 to 20"
        sample.logits_topk = iv4
    fi = json_key(line, "fuse_group")
    if fi >= 0:
        var g = 0
        if not json_int(line, fi, g) or g < 1:
            return "fuse_group must be a positive integer"
        sample.fuse_group = g
        var k = 0
        fi = json_key(line, "fuse_k")
        if fi < 0 or not json_int(line, fi, k) or k < 1 or k > 8:
            return "fuse_group needs fuse_k from 1 to 8"
        sample.fuse_k = k
        fi = json_key(line, "fuse_w")
        if fi >= 0 and not json_float(line, fi, sample.fuse_w):
            return "fuse_w must be a number"
        fi = json_key(line, "fuse_mode")
        if fi >= 0 and (not json_int(line, fi, sample.fuse_mode) or sample.fuse_mode < 0 or sample.fuse_mode > 4):
            return "fuse_mode must be 0, 1, 2, 3 or 4"
        fi = json_key(line, "fuse_alpha")
        if fi >= 0 and not json_float(line, fi, sample.fuse_alpha):
            return "fuse_alpha must be a number"
    return _parse_shape_fields(line, sample)


def json_value_span(line: String, start: Int) -> Int:
    # `start` points at the first byte of a JSON value. Returns the index
    # one past the value's last byte, or -1 if malformed/truncated. Handles
    # nested objects/arrays and quoted strings (with escapes) so a whole
    # schema object can be sliced out verbatim without a real JSON parser on
    # this side (grammar.json_value.parse_json_bytes does the real parse,
    # once the sliced text reaches it).
    var b = line.as_bytes()
    var n = len(b)
    if start >= n:
        return -1
    var c = b[start]
    if c == 34:  # string
        var i = start + 1
        while i < n:
            if b[i] == 92:
                i += 2
                continue
            if b[i] == 34:
                return i + 1
            i += 1
        return -1
    if c == 123 or c == 91:  # object / array
        var close: UInt8 = 125 if c == 123 else 93
        var depth = 0
        var i = start
        var in_str = False
        while i < n:
            var ch = b[i]
            if in_str:
                if ch == 92:
                    i += 2
                    continue
                if ch == 34:
                    in_str = False
                i += 1
                continue
            if ch == 34:
                in_str = True
            elif ch == c:
                depth += 1
            elif ch == close:
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return -1
    # number / true / false / null: scan to the next structural byte.
    var i = start
    while i < n and b[i] != 44 and b[i] != 125 and b[i] != 93 and b[i] != 32 and b[i] != 9:
        i += 1
    return i


def parse_schema_field(line: String) -> String:
    # A5/JSON-enforcement item 1: {"schema": {...}} carries
    # response_format.json_schema.schema verbatim from main.rs. Returns the
    # raw JSON text of the object, or "" when the field is absent or
    # malformed (absent is the normal case: only a response_format request
    # sends it). A separate function, not a parse_request field, so every
    # existing call site (engine.mojo, spark.mojo) is unaffected until each
    # opts in.
    var i = json_key(line, "schema")
    if i < 0:
        return ""
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 123:
        return ""
    var end = json_value_span(line, i)
    if end < 0:
        return ""
    return String(line[byte=i:end])


def parse_tool_grammar_field(line: String) -> String:
    # {"tool_grammar": [tools...]}: the request's OpenAI `tools` array verbatim; spark then decodes under
    # llama-server's tool-call grammar for those tools. "" when absent or not an array.
    var i = json_key(line, "tool_grammar")
    if i < 0:
        return ""
    var b = line.as_bytes()
    if i >= len(b) or b[i] != 91:
        return ""
    var end = json_value_span(line, i)
    if end < 0:
        return ""
    return String(line[byte=i:end])


def parse_str_field(line: String, key: String) -> String:
    # A top-level string field ("" when absent or not a string). json_str
    # decodes only \\ and \" -- main.rs keeps control bytes out of the
    # tool regexes for that reason.
    var i = json_key(line, key)
    var v = String("")
    if i < 0 or not json_str(line, i, v):
        return ""
    return v


def parse_reasoning_field(line: String) -> Bool:
    # JSON-enforcement item 2: {"reasoning": BOOL}, main.rs's own read of
    # chat_template_kwargs.enable_thinking (default true, matching Qwythos's
    # template: reasoning is on unless the caller explicitly turns it off).
    # Only meaningful alongside "schema" -- the reasoning-boundary scan is
    # skipped entirely when there is no grammar to gate.
    var i = json_key(line, "reasoning")
    if i < 0:
        return True
    var b = line.as_bytes()
    if i < len(b) and b[i] == 102:
        return False
    return True
