"""spark's copy of llama-server's tool-call grammar (grammar_rt.compile_llama_tool_matcher) against tokens llama
generated under that grammar: the mask must allow every generated token. Per file: accepted/total over all generated
tokens (tokens before the `<tool_call>\\n` trigger are free in llama too), the constrained ones, the mean mask size.

Build: ./.venv/bin/mojo build serve/test_llama_tool_grammar.mojo -I serve -I . -o BIN
Run:   BIN PACK_DIR TOOLS.json MUTANT GEN.txt...   (GEN.txt: one row per line, generated token ids split by spaces;
       MUTANT 0 = the real grammar, 1 = the closing-tag rule dropped). Exit 1 unless every file is 100 %.
"""
from std.sys import argv
from grammar.automaton import Bitset
from grammar_rt import GrammarRuntime, compile_llama_tool_matcher, tool_trigger_feed, tool_fill_mask, tool_accept


def read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def main() raises:
    var a = argv()
    if len(a) < 5:
        raise Error("usage: PACK TOOLS.json MUTANT GEN.txt...")
    var rt = GrammarRuntime(String(a[1]))
    var proto = compile_llama_tool_matcher(rt, read_text(String(a[2])), Int(String(a[3])))
    var bad = 0
    for fi in range(4, len(a)):
        var rows = 0
        var total = 0
        var accepted = 0
        var constrained = 0
        var allowed = 0
        var first = String("")
        for line in read_text(String(a[fi])).split("\n"):
            if line.strip().byte_length() == 0:
                continue
            rows += 1
            var m = proto.copy()
            var buf = List[UInt8]()
            var hit = False
            var mask = Bitset(rt.vocab_size)
            for w in line.split(" "):
                if w.byte_length() == 0:
                    continue
                var tok = Int(String(w))
                total += 1
                if not hit:
                    accepted += 1
                    hit = tool_trigger_feed(buf, m, tok)
                    continue
                constrained += 1
                tool_fill_mask(m, mask)
                allowed += mask.count()
                if mask.get_bit(tok) and tool_accept(m, tok):
                    accepted += 1
                else:
                    if first == "":
                        first = "row " + String(rows) + " token " + String(tok) + " at " + String(total)
                    break
        var pct = Float64(accepted) * 100.0 / Float64(total) if total > 0 else 0.0
        print(String(a[fi]) + ": accepted " + String(accepted) + "/" + String(total) + " (" + String(pct) + " %) rows " + String(rows)
              + " constrained " + String(constrained) + " mean mask " + String(allowed // max(constrained, 1)) + (" first miss " + first if first != "" else ""))
        if accepted != total:
            bad += 1
    if bad > 0:
        raise Error("FAIL: " + String(bad) + " file(s) below 100 %")
    print("PASS all files 100 %")
