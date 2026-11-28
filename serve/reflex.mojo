# Reflex (docs/plans/2026-11-28-reflex.md, items R1 to R3): the engine reads a loop-state probe on its own residual
# once per decoded position and acts only while the fault is there.
#   R1 BARO_PROBE=PROBE.bin (docs format in mojo-neuron docs/format-probe.md: int32 magic "PROB", version 1, layer, h,
#      f32 thr, bias, u[h]) or the request field "probe": PATH ("off" = none). Score = u . x - bias, x = the residual
#      after block `layer`, computed on the device; under BARO_SERVE it rides the per-token copy that already ends in
#      the token sync. "probe_scores": 1 adds "score" to every token line; "probe_thr": T overrides the file's thr.
#   R2 "reflex": off|ban|proj|both|stop|replay (BARO_REFLEX, default off), "reflex_k" K (8), "reflex_m" M (2),
#      "reflex_w" W (32), "reflex_f" F (3). M generated positions in a row over thr fire: rewind to position
#      q = min(pos + 1 - K, first over position), never into the prompt, then for W positions act: ban drops the token
#      first chosen at q, proj removes u from the residual at the probe layer, both does both; replay acts not at all
#      (the rewind proof: it must reproduce the same tokens). No fire inside an act span. Fire F + 1 (stop: fire 1)
#      ends the request with finish "reflex_stop". Every fire prints one {"id","reflex":"fire",...} line.
#   R4 "reflex": fork, "reflex_n" N (3, at most 8): on a fire the engine tries N continuations from q, one after the
#      other: trial j bans the first token and the tokens of trials 0..j-1 at q, so it takes the next choice there, and
#      runs W positions. Cost of a trial = its positions over thr, then its mean score. The cheapest trial is kept: the
#      engine rewinds once more and replays it (not when it is the last trial). One {"reflex":"choose"} line per fire.
#   R3 BARO_RECORD_DIR=DIR: a ring of the last 64 decoded positions (residual at the probe layer before any proj,
#      top-1 logprob; tokens and scores from the engine's own buffers) written on a fault (fire, cap hit, grammar dead
#      end) as loopcap records (rec.f32, N_LAYERS x (FFN + H) f32, the probe layer's residual slot filled, zeros
#      elsewhere) + rec.lab (label TAB request) + rec.tsv (req, kind, pos, in_tok, out_tok, score, top1_lp).
# Off (no probe) launches nothing and prints nothing extra.
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from reflex_kernels import amar_probe_dot, amar_set_one, amar_top_lp, RT, P32
from serve_proto import json_key, json_int, json_str, json_float
from profile import H, FFN, VOCAB, N_LAYERS, TMAX

comptime f32 = DType.float32
comptime RING = 64


def mode_name(i: Int) -> String:
    return "ban" if i == 1 else "proj" if i == 2 else "both" if i == 3 else "stop" if i == 4 else "replay" if i == 5 else "fork" if i == 6 else "off"


def mode_code(s: String) raises -> Int:
    for i in range(7):
        if s == mode_name(i):
            return i
    raise Error("reflex mode " + s + ": want off|ban|proj|both|stop|replay|fork")


def ptr(b: DeviceBuffer[f32]) -> P32:
    return P32(unsafe_from_address=Int(b.unsafe_ptr()))


struct Reflex(Movable):
    var path: String  # loaded probe file ("" = none)
    var layer: Int
    var thr: Float32
    var file_thr: Float32  # thr of the probe file; "probe_thr" overrides it for one request
    var bias: Float32
    var on: Bool  # probe runs this request
    var mode: Int
    var k: Int
    var m: Int
    var w: Int
    var f: Int
    var scores: Bool
    var env_path: String
    var u_d: DeviceBuffer[f32]
    var sc_d: DeviceBuffer[f32]
    var sc_h: HostBuffer[f32]
    var rec_dir: String
    var rx_d: DeviceBuffer[f32]  # ring residuals [RING, H]
    var lp_d: DeviceBuffer[f32]  # ring top-1 logprobs [RING]
    var slot_pos: List[Int]
    # per request
    var run: Int
    var fires: Int
    var span_end: Int
    var ban_pos: Int
    var ban_tok: Int
    var last: Float32
    var n: Int  # fork: trials per fire
    var bans: List[Int]  # tokens dropped at ban_pos; the first nban are active
    var nban: Int
    var trial: Int  # fork: running trial, -1 = none
    var cost: Int
    var csum: Float32
    var best: Int
    var bcost: Int
    var bsum: Float32

    def __init__(out self, ctx: DeviceContext) raises:
        self.path = ""
        self.layer = 0
        self.thr = 0
        self.file_thr = 0
        self.bias = 0
        self.on = False
        self.mode = 0
        self.k = 8
        self.m = 2
        self.w = 32
        self.f = 3
        self.scores = False
        self.env_path = getenv("BARO_PROBE", "")
        self.rec_dir = getenv("BARO_RECORD_DIR", "")
        self.u_d = ctx.enqueue_create_buffer[f32](H)
        self.sc_d = ctx.enqueue_create_buffer[f32](TMAX)
        self.sc_h = ctx.enqueue_create_host_buffer[f32](1)
        self.rx_d = ctx.enqueue_create_buffer[f32](RING * H if self.rec_dir != "" else 1)
        self.lp_d = ctx.enqueue_create_buffer[f32](RING)
        self.slot_pos = List[Int](length=RING, fill=-1)
        self.run = 0
        self.fires = 0
        self.span_end = -1
        self.ban_pos = -1
        self.ban_tok = -1
        self.last = 0
        self.n = 3
        self.bans = List[Int]()
        self.nban = 0
        self.trial = -1
        self.cost = 0
        self.csum = 0
        self.best = -1
        self.bcost = 0
        self.bsum = 0
        if self.env_path != "":
            var p = self.env_path.copy()
            self.load(ctx, p)
            self.on = True
        self.defaults()

    def defaults(mut self) raises:
        self.mode = mode_code(getenv("BARO_REFLEX", "off"))
        self.k = Int(getenv("BARO_REFLEX_K", "8"))
        self.m = Int(getenv("BARO_REFLEX_M", "2"))
        self.w = Int(getenv("BARO_REFLEX_W", "32"))
        self.f = Int(getenv("BARO_REFLEX_F", "3"))
        self.n = 3
        self.scores = False

    def load(mut self, ctx: DeviceContext, path: String) raises:
        var b = open(path, "r").read_bytes()
        if len(b) != 24 + 4 * H:
            raise Error("probe " + path + ": " + String(len(b)) + " bytes, want " + String(24 + 4 * H) + " (h " + String(H) + ")")
        var iw = b.unsafe_ptr().unsafe_bitcast[Int32]()
        var fw = b.unsafe_ptr().unsafe_bitcast[Float32]()
        if iw[0] != 0x424F5250 or iw[1] != 1 or Int(iw[3]) != H or iw[2] < 0 or Int(iw[2]) >= N_LAYERS:
            raise Error("probe " + path + ": bad header (magic, version 1, layer < " + String(N_LAYERS) + ", h " + String(H) + ")")
        self.layer = Int(iw[2])
        self.thr = fw[4]
        self.file_thr = fw[4]
        self.bias = fw[5]
        var uh = ctx.enqueue_create_host_buffer[f32](H)
        for j in range(H):
            uh[j] = fw[6 + j]
        ctx.enqueue_copy(dst_buf=self.u_d, src_buf=uh)
        ctx.synchronize()
        self.path = path

    def request(mut self, ctx: DeviceContext, line: String) -> String:
        """Per-request fields; returns an error text or ""."""
        try:
            self.defaults()
            var p = self.env_path
            var i = json_key(line, "probe")
            if i >= 0 and not json_str(line, i, p):
                return "probe must be a path string or \"off\""
            self.on = p != "" and p != "off"
            if self.on and p != self.path:
                self.load(ctx, p)
            self.thr = self.file_thr
            var t: Float64 = 0
            i = json_key(line, "probe_thr")
            if i >= 0:
                if not json_float(line, i, t):
                    return "probe_thr must be a number"
                self.thr = Float32(t)
            var s = String("")
            i = json_key(line, "reflex")
            if i >= 0:
                if not json_str(line, i, s):
                    return "reflex must be one of off|ban|proj|both|stop|replay|fork"
                self.mode = mode_code(s)
            var keys: List[String] = ["reflex_k", "reflex_m", "reflex_w", "reflex_f", "probe_scores", "reflex_n"]
            var vals: List[Int] = [self.k, self.m, self.w, self.f, 0, self.n]
            for q in range(len(keys)):
                i = json_key(line, keys[q])
                if i >= 0 and not json_int(line, i, vals[q]):
                    return keys[q] + " must be an integer"
            self.k = vals[0]
            self.m = max(vals[1], 1)
            self.w = vals[2]
            self.f = vals[3]
            self.scores = vals[4] != 0
            self.n = min(max(vals[5], 1), 8)
            if self.mode == 6 and self.w < 1:
                return "reflex fork needs reflex_w >= 1"
            if (self.mode != 0 or self.scores) and not self.on:
                return "reflex / probe_scores need a probe (BARO_PROBE or \"probe\": PATH)"
        except e:
            return String(e)
        return ""

    def begin(mut self):
        self.run = 0
        self.fires = 0
        self.span_end = -1
        self.ban_pos = -1
        self.ban_tok = -1
        self.bans.clear()
        self.nban = 0
        self.trial = -1

    def at_layer(mut self, ctx: DeviceContext, x_d: DeviceBuffer[f32], pos: Int, n_prompt: Int) raises:
        """After block `layer` at position pos: record the residual, then score it (and project it inside a proj span)."""
        if self.rec_dir != "" and pos >= n_prompt - 1:
            var sl = pos % RING
            ctx.enqueue_copy(dst_buf=DeviceBuffer[f32](ctx, self.rx_d.unsafe_ptr().unsafe_offset(sl * H), H, owning=False),
                src_buf=DeviceBuffer[f32](ctx, x_d.unsafe_ptr(), H, owning=False))
            self.slot_pos[sl] = pos
        var proj = 1 if (self.mode == 2 or self.mode == 3) and pos < self.span_end else 0
        ctx.enqueue_function[amar_probe_dot](ptr(x_d), ptr(self.u_d), self.bias, ptr(self.sc_d), Int32(pos), Int32(proj), Int32(H),
            grid_dim=1, block_dim=RT)

    def at_head(mut self, ctx: DeviceContext, logits_d: DeviceBuffer[f32], pos: Int, n_prompt: Int) raises:
        """After the head GEMV: keep the top-1 logprob for the recorder, then the ban (one logit to -inf)."""
        if self.rec_dir != "" and pos >= n_prompt - 1:
            ctx.enqueue_function[amar_top_lp](ptr(logits_d), Int32(VOCAB), ptr(self.lp_d), Int32(pos % RING), grid_dim=1, block_dim=RT)
        if pos == self.ban_pos:
            for j in range(self.nban):
                ctx.enqueue_function[amar_set_one](ptr(logits_d), Int32(self.bans[j]), Float32(-3.0e38), grid_dim=1, block_dim=32)

    def read_score(mut self, ctx: DeviceContext, pos: Int) raises:
        """Enqueue the 4-byte score copy before the caller's per-token synchronize (no sync of its own)."""
        ctx.enqueue_copy(dst_buf=self.sc_h, src_buf=DeviceBuffer[f32](ctx, self.sc_d.unsafe_ptr().unsafe_offset(pos), 1, owning=False))

    def step(mut self, ctx: DeviceContext, pos: Int, n_prompt: Int, prompt: List[Int], mut gen: List[Int], tok: Int, req: Int) raises -> Int:
        """After the token sync of position pos; tok is the new token, not yet in gen. -1 go on, -2 stop, q >= 0 rewind to q."""
        self.last = self.sc_h[0]
        if self.trial >= 0 and pos < self.span_end:
            self.cost += 1 if self.last > self.thr else 0
            self.csum += self.last
            if pos < self.span_end - 1:
                return -1
            var fq = self.ban_pos
            if self.best < 0 or self.cost < self.bcost or (self.cost == self.bcost and self.csum < self.bsum):
                self.best = self.trial
                self.bcost = self.cost
                self.bsum = self.csum
            self.bans.append(gen[fq + 1 - n_prompt] if fq + 1 - n_prompt < len(gen) else tok)
            if self.trial + 1 < self.n:
                self.trial += 1
                self.nban = self.trial + 1
            else:
                print(String("{\"id\":") + String(req) + ",\"reflex\":\"choose\",\"trial\":" + String(self.best) + ",\"of\":" + String(self.n)
                    + ",\"over\":" + String(self.bcost) + ",\"tok\":" + String(self.bans[self.best + 1]) + "}")
                var keep_last = self.best == self.trial
                self.trial = -1
                if keep_last:
                    return -1
                self.nban = self.best + 1
            self.cost = 0
            self.csum = 0
            self.span_end = fq + self.w
            while len(gen) > fq + 1 - n_prompt:
                _ = gen.pop()
            return fq
        if self.mode == 0 or pos < self.span_end:
            return -1
        self.run = self.run + 1 if self.last > self.thr else 0
        if self.run < self.m:
            return -1
        var fire = pos - self.m + 1
        var stop = self.mode == 4 or self.fires >= self.f
        var q = max(min(pos + 1 - self.k, fire), n_prompt - 1)
        print(String("{\"id\":") + String(req) + ",\"reflex\":\"" + ("stop" if stop else "fire") + "\",\"pos\":" + String(pos - n_prompt + 1)
            + ",\"fire\":" + String(fire - n_prompt + 1) + ",\"score\":" + String(self.last) + ",\"mode\":\"" + mode_name(self.mode)
            + "\",\"keep\":" + String(q + 1 - n_prompt) + "}")
        if self.rec_dir != "":
            self.dump(ctx, "FIRE", pos, n_prompt, prompt, gen, tok, req)
        if stop:
            return -2
        self.fires += 1
        self.run = 0
        self.span_end = q + self.w
        self.ban_pos = q if self.mode == 1 or self.mode == 3 or self.mode == 6 else -1
        self.ban_tok = gen[q + 1 - n_prompt] if q + 1 - n_prompt < len(gen) else tok
        self.bans.clear()
        self.bans.append(self.ban_tok)
        self.nban = 1
        if self.mode == 6:
            self.trial = 0
            self.cost = 0
            self.csum = 0
            self.best = -1
        while len(gen) > q + 1 - n_prompt:
            _ = gen.pop()
        return q

    def tok_line(self, id: Int, tok: Int) -> String:
        return String("{\"id\":") + String(id) + ",\"tok\":" + String(tok) + ",\"score\":" + String(self.last) + "}"

    def done_field(self) -> String:
        return String(",\"fires\":") + String(self.fires) if self.on else String("")

    def dump(mut self, ctx: DeviceContext, kind: String, pos: Int, n_prompt: Int, prompt: List[Int], gen: List[Int], tok: Int, req: Int) raises:
        """Flight recorder: the valid ring positions up to pos, as loopcap records + labels + a side table."""
        var xh = ctx.enqueue_create_host_buffer[f32](RING * H)
        var lh = ctx.enqueue_create_host_buffer[f32](RING)
        var sh = ctx.enqueue_create_host_buffer[f32](pos + 1)
        ctx.enqueue_copy(dst_buf=xh, src_buf=self.rx_d)
        ctx.enqueue_copy(dst_buf=lh, src_buf=self.lp_d)
        ctx.enqueue_copy(dst_buf=sh, src_buf=DeviceBuffer[f32](ctx, self.sc_d.unsafe_ptr(), pos + 1, owning=False))
        ctx.synchronize()
        var zero = List[Float32](length=N_LAYERS * (FFN + H), fill=0)
        var off = N_LAYERS * FFN + self.layer * H
        var lab = String("")
        var tsv = String("")
        with open(self.rec_dir + "/rec.f32", "a") as f:
            for p in range(max(pos - RING + 1, n_prompt - 1), pos + 1):
                var sl = p % RING
                if self.slot_pos[sl] != p:
                    continue
                for j in range(H):
                    zero[off + j] = xh[sl * H + j]
                f.write_bytes(Span[UInt8](unsafe_ptr=zero.unsafe_ptr().bitcast[UInt8](), length=len(zero) * 4))
                lab += kind + "\t" + String(req) + "\n"
                var tin = prompt[p] if p < n_prompt else gen[p - n_prompt]
                var tout = gen[p + 1 - n_prompt] if p + 1 - n_prompt < len(gen) else tok
                tsv += String(req) + "\t" + kind + "\t" + String(p) + "\t" + String(tin) + "\t" + String(tout) + "\t" + String(sh[p]) + "\t" + String(lh[sl]) + "\n"
        with open(self.rec_dir + "/rec.lab", "a") as f:
            f.write(lab)
        with open(self.rec_dir + "/rec.tsv", "a") as f:
            f.write(tsv)
