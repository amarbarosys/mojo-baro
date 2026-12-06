"""Native Mojo tokenizer + byte-exact UTF-8 streaming helper for mojo-baro."""

from std.collections import Dict, List


struct Q4XTok:
    var id_to_bytes: List[List[UInt8]]
    var pending: List[UInt8]

    def __init__(out self):
        self.id_to_bytes = List[List[UInt8]]()
        self.pending = List[UInt8]()

    def add_bytes(mut self, var b: List[UInt8]):
        self.id_to_bytes.append(b^)

    def add_token(mut self, raw: String):
        var b = List[UInt8]()
        for byte in raw.as_bytes():
            b.append(byte)
        self.id_to_bytes.append(b^)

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
    tok.add_token("hello ")
    var b1: List[UInt8] = [0xF0, 0x9F]  # split 4-byte UTF-8 emoji
    var b2: List[UInt8] = [0x9A, 0x80]
    tok.add_bytes(b1^)
    tok.add_bytes(b2^)
    var s0 = tok.decode_step(0)
    var s1 = tok.decode_step(1)
    var s2 = tok.decode_step(2)
    if s0 != "hello " or s1 != "" or s2 != "🚀":
        raise Error("FAIL q4x_tok self_test")
    print("PASS q4x_tok self_test (byte-exact UTF-8 streaming)")
