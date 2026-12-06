"""Native Mojo tokenizer + byte-exact UTF-8 streaming helper for mojo-baro."""

from std.collections import Dict, List


struct Q4XTok:
    var id_to_bytes: List[List[UInt8]]
    var token_to_id: Dict[String, Int32]
    var merges: Dict[String, Int32]
    var pending: List[UInt8]

    def __init__(out self):
        self.id_to_bytes = List[List[UInt8]]()
        self.token_to_id = Dict[String, Int32]()
        self.merges = Dict[String, Int32]()
        self.pending = List[UInt8]()

    def add_bytes(mut self, var b: List[UInt8]):
        self.id_to_bytes.append(b^)

    def add_token(mut self, raw: String):
        var idx = Int32(len(self.id_to_bytes))
        self.token_to_id[raw] = idx
        var b = List[UInt8]()
        for byte in raw.as_bytes():
            b.append(byte)
        self.id_to_bytes.append(b^)

    def add_merge(mut self, a: String, b: String, rank: Int32):
        self.merges[a + " " + b] = rank

    def encode(self, text: String) -> List[Int32]:
        var out = List[Int32]()
        if text == "":
            return out^
        var syms = List[String]()
        for byte in text.as_bytes():
            var s = List[UInt8](capacity=1)
            s.append(byte)
            syms.append(String(unsafe_from_utf8=s))
        while len(syms) >= 2:
            var best_rank: Int32 = 1 << 30
            var best_i = -1
            for i in range(len(syms) - 1):
                var key = syms[i] + " " + syms[i + 1]
                if key in self.merges:
                    var r = self.merges.get(key, 1 << 30)
                    if r < best_rank:
                        best_rank = r
                        best_i = i
            if best_i < 0:
                break
            var merged = syms[best_i] + syms[best_i + 1]
            var next_syms = List[String]()
            var i = 0
            while i < len(syms):
                if i == best_i:
                    next_syms.append(merged)
                    i += 2
                else:
                    next_syms.append(syms[i])
                    i += 1
            syms = next_syms^
        for s in syms:
            if s in self.token_to_id:
                out.append(self.token_to_id.get(s, -1))
        return out^

    def decode_step(mut self, id: Int32) -> String:
        var idx = Int(id)
        if idx < 0 or idx >= len(self.id_to_bytes):
            return ""
        for b in self.id_to_bytes[idx]:
            self.pending.append(b)
        # Flush complete UTF-8 sequences only
        var n = len(self.pending)
        if n == 0:
            return ""
        var valid_end = 0
        var i = 0
        while i < n:
            var c = self.pending[i]
            var need = 1
            if (c & 0x80) == 0:
                need = 1
            elif (c & 0xE0) == 0xC0:
                need = 2
            elif (c & 0xF0) == 0xE0:
                need = 3
            elif (c & 0xF8) == 0xF0:
                need = 4
            if i + need > n:
                break
            valid_end = i + need
            i += need
        if valid_end == 0:
            return ""
        var out_bytes = List[UInt8](capacity=valid_end)
        for j in range(valid_end):
            out_bytes.append(self.pending[j])
        var rem = List[UInt8]()
        for j in range(valid_end, n):
            rem.append(self.pending[j])
        self.pending = rem^
        return String(unsafe_from_utf8=out_bytes)


def main() raises:
    var tok = Q4XTok()
    tok.add_token("h")
    tok.add_token("e")
    tok.add_token("l")
    tok.add_token("o")
    tok.add_token("he")
    tok.add_token("ll")
    tok.add_token("hello")
    tok.add_merge("h", "e", 0)
    tok.add_merge("l", "l", 1)
    tok.add_merge("he", "ll", 2)
    tok.add_merge("hell", "o", 3)
    var enc = tok.encode("he")
    if len(enc) != 1 or enc[0] != 4:
        raise Error("FAIL q4x_tok encode")
    var b1: List[UInt8] = [0xF0, 0x9F]  # split 4-byte UTF-8 emoji
    var b2: List[UInt8] = [0x9A, 0x80]
    tok.add_bytes(b1^)
    tok.add_bytes(b2^)
    var s0 = tok.decode_step(4)
    var s1 = tok.decode_step(7)
    var s2 = tok.decode_step(8)
    if s0 != "he" or s1 != "" or s2 != "🚀":
        raise Error("FAIL q4x_tok self_test")
    print("PASS q4x_tok self_test (BPE encode + byte-exact UTF-8 streaming)")
