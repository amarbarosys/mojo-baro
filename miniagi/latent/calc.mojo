"""calc: the bench's calculator tool (+ - * / parentheses, unary minus, decimals; commas and $ ignored) and the
GSM8K answer normaliser. Shared by run.mojo (tool loop) and benchprep (gates, report)."""


struct Calc:
    var s: List[UInt8]
    var i: Int
    var ok: Bool

    def __init__(out self, text: String):
        self.s = List[UInt8]()
        for b in text.as_bytes():
            if Int(b) != ord(",") and Int(b) != ord("$") and Int(b) != ord(" "):
                self.s.append(b)
        self.i = 0
        self.ok = True

    def peek(self) -> Int:
        return Int(self.s[self.i]) if self.i < len(self.s) else 0

    def num(mut self) -> Float64:
        var v: Float64 = 0
        var frac: Float64 = 0
        var scale: Float64 = 1
        var seen = False
        while self.i < len(self.s):
            var c = self.peek()
            if c >= 48 and c <= 57:
                seen = True
                if frac > 0:
                    scale /= 10
                    v += Float64(c - 48) * scale
                else:
                    v = v * 10 + Float64(c - 48)
            elif c == ord(".") and frac == 0:
                frac = 1
            else:
                break
            self.i += 1
        if not seen:
            self.ok = False
        return v

    def atom(mut self) -> Float64:
        var c = self.peek()
        if c == ord("-"):
            self.i += 1
            return -self.atom()
        if c == ord("("):
            self.i += 1
            var v = self.expr()
            if self.peek() != ord(")"):
                self.ok = False
            self.i += 1
            return v
        return self.num()

    def term(mut self) -> Float64:
        var v = self.atom()
        while self.ok and (self.peek() == ord("*") or self.peek() == ord("/")):
            var op = self.peek()
            self.i += 1
            var r = self.atom()
            if op == ord("*"):
                v *= r
            elif r == 0:
                self.ok = False
            else:
                v /= r
        return v

    def expr(mut self) -> Float64:
        var v = self.term()
        while self.ok and (self.peek() == ord("+") or self.peek() == ord("-")):
            var op = self.peek()
            self.i += 1
            var r = self.term()
            v = v + r if op == ord("+") else v - r
        return v


def calc(text: String) -> Tuple[Bool, Float64]:
    var c = Calc(text)
    var v = c.expr()
    return (c.ok and c.i == len(c.s) and len(c.s) > 0, v)


def fmt(v: Float64) -> String:
    """Integers without a decimal point, else up to 6 places with trailing zeros cut (GSM8K style)."""
    var r = Float64(Int(v + 0.5)) if v >= 0 else -Float64(Int(-v + 0.5))
    if abs(v - r) < 1e-9:
        return String(Int(r))
    var s = String(Float64(Int(v * 1e6 + (0.5 if v >= 0 else -0.5))) / 1e6)
    var e = s.byte_length()
    while e > 1 and s.as_bytes()[e - 1] == UInt8(ord("0")):
        e -= 1
    return String(s[byte=0:e])


def same_number(a: String, b: String) -> Bool:
    """GSM8K exact match: both parse as numbers (commas, $, spaces ignored) and are equal within 1e-6."""
    var x = calc(a)
    var y = calc(b)
    return x[0] and y[0] and abs(x[1] - y[1]) < 1e-6
