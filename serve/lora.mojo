"""Multi-LoRA hot swap on the spark engine (item 22): BLOR01 packs resident in VRAM, picked per request by name.

BLOR01 (little endian), written by tools/lora-pack.mojo and tools/lora-synth.mojo:
  8 bytes   "BLOR01" and two zero bytes
  u32 n_targets, u32 rank, f32 alpha
  n_targets records of 20 bytes: u16 layer, u16 kind (0 q, 1 k, 2 v, 3 o, 4 up, 5 down, 6 gate),
                                 u32 in, u32 out, u32 a_off, u32 b_off   (offsets in f32 elements from the data start)
  f32 data: per target A [rank, in] then B [out, rank], both row major
Scale applied to one adapter = request scale * alpha / rank. The side path y += scale * B (A x) runs after the base GEMV.
"""
from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceContext, DeviceBuffer
from serve_proto import json_key, json_str, json_float
from spark_feat import amar_lora_apply, LORA_BLOCK, LORA_RMAX

comptime LORA_KINDS = 7
comptime LORA_MAX = 4
comptime LK_Q = 0
comptime LK_K = 1
comptime LK_V = 2
comptime LK_O = 3
comptime LK_UP = 4
comptime LK_DOWN = 5
comptime LK_GATE = 6
comptime LORA_REC = 20
comptime LORA_HEAD = 20


def le16(b: List[UInt8], o: Int) -> Int:
    return Int(b[o]) | (Int(b[o + 1]) << 8)


def le32(b: List[UInt8], o: Int) -> Int:
    return le16(b, o) | (le16(b, o + 2) << 16)


struct LoraPack(Movable):
    var name: String
    var rank: Int
    var alpha: Float32
    var layer: List[Int]
    var kind: List[Int]
    var n_in: List[Int]
    var n_out: List[Int]
    var a_off: List[Int]
    var b_off: List[Int]
    var slot: List[Int]
    var data: DeviceBuffer[DType.float32]
    var bytes: Int

    def __init__(out self, ctx: DeviceContext, name: String, path: String, n_layers: Int) raises:
        self.name = name
        var b = open(path, "r").read_bytes()
        if len(b) < LORA_HEAD or String(unsafe_from_utf8=Span(b)[0:6]) != "BLOR01":
            raise Error("lora " + name + ": " + path + " is not a BLOR01 pack")
        var nt = le32(b, 8)
        self.rank = le32(b, 12)
        self.alpha = bitcast[DType.float32, 1](UInt32(le32(b, 16)))[0]
        if self.rank < 1 or self.rank > LORA_RMAX:
            raise Error("lora " + name + ": rank " + String(self.rank) + " outside 1.." + String(LORA_RMAX))
        self.layer = List[Int]()
        self.kind = List[Int]()
        self.n_in = List[Int]()
        self.n_out = List[Int]()
        self.a_off = List[Int]()
        self.b_off = List[Int]()
        self.slot = List[Int](length=n_layers * LORA_KINDS, fill=-1)
        var dstart = LORA_HEAD + nt * LORA_REC
        if len(b) < dstart:
            raise Error("lora " + name + ": truncated header")
        var nf = 0
        for t in range(nt):
            var o = LORA_HEAD + t * LORA_REC
            var l = le16(b, o)
            var k = le16(b, o + 2)
            if l >= n_layers or k >= LORA_KINDS:
                raise Error("lora " + name + ": target " + String(t) + " layer " + String(l) + " kind " + String(k) + " out of range")
            self.layer.append(l)
            self.kind.append(k)
            self.n_in.append(le32(b, o + 4))
            self.n_out.append(le32(b, o + 8))
            self.a_off.append(le32(b, o + 12))
            self.b_off.append(le32(b, o + 16))
            self.slot[l * LORA_KINDS + k] = t
            nf = max(nf, max(self.a_off[t] + self.rank * self.n_in[t], self.b_off[t] + self.n_out[t] * self.rank))
        if len(b) != dstart + nf * 4:
            raise Error("lora " + name + ": file is " + String(len(b)) + " bytes, header says " + String(dstart + nf * 4))
        self.bytes = nf * 4
        self.data = ctx.enqueue_create_buffer[DType.float32](max(nf, 1))
        var h = ctx.enqueue_create_host_buffer[DType.float32](max(nf, 1))
        var hb = h.unsafe_ptr().unsafe_bitcast[UInt8]()
        for i in range(nf * 4):
            hb[i] = b[dstart + i]
        ctx.enqueue_copy(dst_buf=self.data, src_buf=h)
        ctx.synchronize()

    def check_dims(self, h: Int, qdim: Int, kvdim: Int, ffn: Int) raises:
        for t in range(len(self.kind)):
            var k = self.kind[t]
            var ei = h
            var eo = qdim
            if k == LK_K or k == LK_V:
                eo = kvdim
            elif k == LK_O:
                ei = qdim
                eo = h
            elif k == LK_UP or k == LK_GATE:
                eo = ffn
            elif k == LK_DOWN:
                ei = ffn
                eo = h
            if self.n_in[t] != ei or self.n_out[t] != eo:
                raise Error("lora " + self.name + ": target layer " + String(self.layer[t]) + " kind " + String(k) + " is " + String(self.n_in[t]) + "x" + String(self.n_out[t]) + ", this model wants " + String(ei) + "x" + String(eo))

    def has(self, layer: Int, kind: Int) -> Bool:
        return self.slot[layer * LORA_KINDS + kind] >= 0


def lora_apply[ADT: DType](
    ctx: DeviceContext, pk: LoraPack, scale: Float32, layer: Int, kind: Int, x_addr: Int, y_addr: Int,
) raises:
    """y += scale * alpha / rank * B (A x) for the target (layer, kind) of the pack; no-op when the pack has none."""
    var t = pk.slot[layer * LORA_KINDS + kind]
    if t < 0:
        return
    var base = Int(pk.data.unsafe_ptr())
    ctx.enqueue_function[amar_lora_apply[ADT]](
        Pointer[Scalar[ADT], MutAnyOrigin](unsafe_from_address=x_addr),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=base + pk.a_off[t] * 4),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=base + pk.b_off[t] * 4),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=y_addr),
        Int32(pk.n_in[t]), Int32(pk.n_out[t]), Int32(pk.rank), scale * pk.alpha / Float32(pk.rank),
        grid_dim=ceildiv(pk.n_out[t], LORA_BLOCK), block_dim=LORA_BLOCK,
    )


def lora_parse_env(spec: String) raises -> List[List[String]]:
    """BARO_LORA value name=path,name=path (at most LORA_MAX) into [[name, path], ...]."""
    var out = List[List[String]]()
    for item in spec.split(","):
        if item.byte_length() == 0:
            continue
        var kv = item.split("=")
        if len(kv) != 2 or kv[0].byte_length() == 0 or kv[1].byte_length() == 0:
            raise Error("BARO_LORA: expected name=path,name=path, got " + String(item))
        for o in out:
            if o[0] == String(kv[0]):
                raise Error("BARO_LORA: name " + String(kv[0]) + " listed twice")
        out.append([String(kv[0]), String(kv[1])])
    if len(out) > LORA_MAX:
        raise Error("BARO_LORA: at most " + String(LORA_MAX) + " adapters")
    return out^


def lora_sites[ADT: DType](
    ctx: DeviceContext, packs: List[LoraPack], ids: List[Int], scales: List[Float32], layer: Int, kind: Int, x_addr: Int, y_addr: Int,
) raises:
    """lora_apply for every adapter of the request, in request order (the deltas add)."""
    for a in range(len(ids)):
        if scales[a] != 0:
            lora_apply[ADT](ctx, packs[ids[a]], scales[a], layer, kind, x_addr, y_addr)


def lora_has_gu(packs: List[LoraPack], ids: List[Int], scales: List[Float32], layer: Int) -> Bool:
    """True when an active adapter (scale != 0) targets the FFN gate or up of this layer: the fused gate-up GEMV cannot take a delta."""
    for a in range(len(ids)):
        if scales[a] != 0 and (packs[ids[a]].has(layer, LK_UP) or packs[ids[a]].has(layer, LK_GATE)):
            return True
    return False


def parse_lora_req(line: String, names: List[String], mut ids: List[Int], mut scales: List[Float32]) -> String:
    """\"lora\":[[\"name\",scale],...] of a request line into adapter indexes and scales; an error text, or empty when fine."""
    var i = json_key(line, "lora")
    var b = line.as_bytes()
    if i < 0 or i >= len(b) or b[i] == 110:
        return String("")
    if len(names) == 0:
        return String("lora: no adapters loaded (start the engine with BARO_LORA=name=path)")
    if b[i] != 91:
        return String("lora must be [[\"name\",scale],...]")
    i += 1
    while True:
        while i < len(b) and (b[i] == 32 or b[i] == 44):
            i += 1
        if i >= len(b):
            return String("lora: unterminated list")
        if b[i] == 93:
            break
        if b[i] != 91:
            return String("lora must be [[\"name\",scale],...]")
        i += 1
        var name = String("")
        if not json_str(line, i, name):
            return String("lora: adapter name must be a string")
        i += 1
        while i < len(b) and (b[i] == 32 or b[i] == 44):
            i += 1
        var sc: Float64 = 1.0
        if i < len(b) and b[i] != 93 and not json_float(line, i, sc):
            return String("lora: scale must be a number")
        while i < len(b) and b[i] != 93:
            i += 1
        i += 1
        if sc < -4.0 or sc > 4.0:
            return String("lora: scale of " + name + " outside -4..4")
        var at = -1
        for n in range(len(names)):
            if names[n] == name:
                at = n
        if at < 0:
            return String("lora: unknown adapter " + name)
        for q in ids:
            if q == at:
                return String("lora: adapter " + name + " listed twice")
        if len(ids) >= LORA_MAX:
            return String("lora: at most " + String(LORA_MAX) + " adapters per request")
        ids.append(at)
        scales.append(Float32(sc))
    return String("")
